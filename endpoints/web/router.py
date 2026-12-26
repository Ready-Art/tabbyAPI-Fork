"""Built-in landing page, live statistics and API-key registration endpoints.

Public (no auth): page assets, /v1/web/info, /v1/web/stats, registration flow.
Admin (admin key): registration review, key usage listing. Key management
mutations reuse the existing /v1/auth/keys/* admin endpoints.

Security: no cookies (header auth only -> CSRF-immune), strict CSP on pages,
all user-supplied text rendered as text on the client, pydantic length caps on
every input, rate limits on challenge/submit/claim/admin-login, constant-time
claim comparison, IPs stored hashed, X-Forwarded-For trusted only when
web.trust_proxy is explicitly enabled.
"""

import pathlib
import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from common import key_registration as reg
from common import key_usage, webstats
import common.auth as auth
from common.auth import check_admin_key
from common.tabby_config import config

router = APIRouter()

# MCP bridge for the chat assistant (per-key gated; mcp.enable config).
from endpoints.web.mcp import router as _mcp_router

router.include_router(_mcp_router)

# Optional E2EE chat sync (per-key quota; web.sync_enable config).
from endpoints.web.sync import router as _sync_router

router.include_router(_sync_router)

_STATIC_DIR = pathlib.Path(__file__).parent / "static"

_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)
_SECURITY_HEADERS = {
    "Content-Security-Policy": _CSP,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class SecureStaticFiles(StaticFiles):
    """Static assets with the page security headers attached."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers.update(_SECURITY_HEADERS)
        return response


def _web_enabled():
    if not config.web.enable:
        raise HTTPException(404, "The web page is disabled on this server.")


def _page(filename: str, extra_connect_src: str = ""):
    headers = dict(_SECURITY_HEADERS)
    if extra_connect_src:
        headers["Content-Security-Policy"] = _CSP.replace(
            "connect-src 'self'", f"connect-src 'self' {extra_connect_src}"
        )
    return FileResponse(_STATIC_DIR / filename, media_type="text/html", headers=headers)


# ---------------------------------------------------------------- pages


@router.get("/", include_in_schema=False)
async def landing_page():
    _web_enabled()
    return _page("index.html")


@router.get("/admin", include_in_schema=False)
async def admin_page():
    _web_enabled()
    return _page("admin.html")


@router.get("/chat", include_in_schema=False)
async def chat_page():
    _web_enabled()
    # Optional external endpoints the browser calls directly (the key never
    # touches this server): BeaverNet (net.beaverai.org), a user-supplied Custom
    # API (any OpenAI-compatible URL), and Open-Terminal REST + its terminal
    # WebSocket. The URLs are per-user and dynamic, so allow the https/http and
    # ws/wss schemes broadly on /chat only. This is browser-direct (like Custom
    # API), not a server proxy — there is no server-side attack surface to gate;
    # Open-Terminal's own API key + CORS allowlist are the security boundary.
    # (http/ws endpoints are still subject to the browser's mixed-content rules
    # when /chat is served over https.)
    return _page("chat.html", extra_connect_src="https://net.beaverai.org https: http: ws: wss:")


@router.get("/sw.js", include_in_schema=False)
async def service_worker():
    """PWA service worker for /chat. Served at the root so its scope can
    cover /chat (Service-Worker-Allowed lifts the /web/static/ path limit).
    The worker never intercepts API requests — only the page/static shell."""
    _web_enabled()
    headers = dict(_SECURITY_HEADERS)
    headers["Service-Worker-Allowed"] = "/"
    return FileResponse(
        _STATIC_DIR / "sw.js", media_type="application/javascript", headers=headers
    )


# ---------------------------------------------------------------- public info


_info_cache = {"ts": 0.0, "data": None}
_stats_cache = {"ts": 0.0, "data": None}


@router.get("/v1/web/info")
async def web_info():
    """Public page info: customization, model card, policies, aux models.
    Never contains keys, key-holder identities, prompts, IPs or paths."""
    _web_enabled()
    now = time.monotonic()
    if _info_cache["data"] is None or now - _info_cache["ts"] > 5:
        _info_cache.update(ts=now, data=webstats.static_info())
    return _info_cache["data"]


@router.get("/v1/web/limits", dependencies=[Depends(auth.check_api_key)])
async def web_limits():
    """Effective abuse limits for the CALLING API key (0 = unlimited).
    Lets browser clients size requests (e.g. max_tokens) to their key."""
    _web_enabled()
    from common import key_limits

    return {"limits": key_limits.limits_for_key(auth.current_api_key.get())}


@router.get("/v1/web/stats")
async def web_stats(since: Optional[float] = None):
    """Live samples + history. since=<unix ts> returns only newer samples
    (incremental polling); omit for the downsampled full history."""
    _web_enabled()
    if not config.web.show_stats:
        raise HTTPException(404, "Statistics are disabled on this server.")
    if since is not None:
        return webstats.snapshot(since=since)
    now = time.monotonic()
    if _stats_cache["data"] is None or now - _stats_cache["ts"] > 1:
        _stats_cache.update(ts=now, data=webstats.snapshot())
    return _stats_cache["data"]


# ---------------------------------------------------------------- registration


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    contact: str = Field("", max_length=128)
    challenge_id: str = Field(..., min_length=1, max_length=64)
    nonce: str = Field(..., min_length=1, max_length=64)
    website: str = Field("", max_length=200)  # honeypot -- humans leave it empty
    fill_ms: int = Field(0, ge=0, le=86_400_000)


class ClaimRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)
    claim_token: str = Field(..., min_length=1, max_length=128)


class ApproveRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)


class DenyRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)
    note: str = Field("", max_length=200)


class RemoveRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=32)


def _registration_enabled():
    _web_enabled()
    if not config.web.registration_enable:
        raise HTTPException(403, "Registration is disabled on this server.")


def _reg_error(e: reg.RegistrationError):
    return HTTPException(e.status, str(e))


@router.post("/v1/web/register/challenge")
async def register_challenge(request: Request):
    """Issue a one-time proof-of-work challenge (rate-limited per IP)."""
    _registration_enabled()
    try:
        return reg.issue_challenge(reg.client_ip(request))
    except reg.RegistrationError as e:
        raise _reg_error(e) from e


@router.post("/v1/web/register")
async def register_submit(request: Request, data: RegisterRequest):
    """Submit a registration request. Returns {id, claim_token} -- the claim
    token is shown ONCE and required to collect the key after approval."""
    _registration_enabled()
    try:
        return reg.submit_registration(
            reg.client_ip(request), data.username, data.contact, data.nonce,
            data.challenge_id, data.website, data.fill_ms,
        )
    except reg.RegistrationError as e:
        raise _reg_error(e) from e


@router.get("/v1/web/register/status/{rid}")
async def register_status(rid: str):
    if len(rid) > 32:
        raise HTTPException(404, "Registration not found.")
    try:
        return reg.registration_status(rid)
    except reg.RegistrationError as e:
        raise _reg_error(e) from e


@router.post("/v1/web/register/claim")
async def register_claim(request: Request, data: ClaimRequest):
    """One-time key reveal with the claim token from submission."""
    _web_enabled()
    try:
        return reg.claim_key(data.id, data.claim_token, reg.client_ip(request))
    except reg.RegistrationError as e:
        raise _reg_error(e) from e


# ---------------------------------------------------------------- admin


@router.post("/v1/web/admin/login")
async def admin_login(request: Request):
    """Rate-limited admin-key check for the /admin console. The key itself is
    sent as X-Admin-Key (or Authorization: Bearer) on every admin call."""
    _web_enabled()
    ip = reg.client_ip(request)
    try:
        reg.rate_limit("admin_login", reg._ip_hash(ip), 10, 600)
    except reg.RegistrationError as e:
        raise _reg_error(e) from e
    if auth.DISABLE_AUTH:
        return {"ok": True}
    key = request.headers.get("x-admin-key")
    if not key:
        authz = request.headers.get("authorization") or ""
        if authz.lower().startswith("bearer "):
            key = authz.split(" ", 1)[1]
    if auth.AUTH_KEYS is None or not key or not auth.AUTH_KEYS.verify_key(key, "admin_key"):
        raise HTTPException(401, "Invalid admin key")
    return {"ok": True}


@router.get("/v1/web/admin/registrations", dependencies=[Depends(check_admin_key)])
async def admin_registrations():
    _web_enabled()
    return {"registrations": reg.list_registrations()}


@router.post(
    "/v1/web/admin/registrations/approve", dependencies=[Depends(check_admin_key)]
)
async def admin_approve(data: ApproveRequest):
    """Approve a pending registration -> creates a TEXT-ONLY user key."""
    _web_enabled()
    try:
        return reg.approve(data.id)
    except reg.RegistrationError as e:
        raise _reg_error(e) from e


@router.post(
    "/v1/web/admin/registrations/deny", dependencies=[Depends(check_admin_key)]
)
async def admin_deny(data: DenyRequest):
    _web_enabled()
    try:
        return reg.deny(data.id, data.note)
    except reg.RegistrationError as e:
        raise _reg_error(e) from e


@router.post(
    "/v1/web/admin/registrations/remove", dependencies=[Depends(check_admin_key)]
)
async def admin_remove_registration(data: RemoveRequest):
    """Delete one registration record (any status) — e.g. spam. Does not revoke
    an already-issued key; that is done on the Keys tab."""
    _web_enabled()
    try:
        return reg.remove(data.id)
    except reg.RegistrationError as e:
        raise _reg_error(e) from e


@router.post(
    "/v1/web/admin/registrations/clear", dependencies=[Depends(check_admin_key)]
)
async def admin_clear_registrations():
    """Delete all processed (non-pending) registration records at once."""
    _web_enabled()
    return reg.clear_processed()


@router.get("/v1/web/admin/usage", dependencies=[Depends(check_admin_key)])
async def admin_usage():
    """User keys joined with timestamped usage, effective abuse limits, current
    window usage and the immutable registrant IP (admin-only)."""
    _web_enabled()
    from common.auth import list_user_keys
    from common import key_limits

    out = []
    for uk in list_user_keys():
        u = key_usage.usage_for_key(uk.key) or {}
        out.append({
            "key": uk.key,
            "user": uk.user,
            "banned": uk.banned,
            "allow_embeddings": uk.allow_embeddings,
            "allow_rerank": uk.allow_rerank,
            "allow_vision": uk.allow_vision,
            "allow_tts": uk.allow_tts,
            "allow_comfyui": uk.allow_comfyui,
            "allow_mcp": uk.allow_mcp,
            "mcp_allowed_urls": uk.mcp_allowed_urls,
            "ip": uk.ip,
            "ips": key_usage.ips_for_key(uk.key),
            "limits": key_limits.limits_for_key(uk.key),
            "window_usage": key_limits.usage_snapshot(uk.key),
            "last_used": u.get("last"),
            "first_seen": u.get("first"),
            "requests": u.get("count", 0),
        })
    return {
        "keys": out,
        "unused_key_days": int(config.web.unused_key_days or 0),
        "default_limits": {
            f: int(getattr(config.limits, "default_" + f, 0) or 0)
            for f in key_limits._LIMIT_FIELDS
        },
    }


# ---------------------------------------------------------------- model switch votes


class VoteProposeRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=128)


class VoteCastRequest(BaseModel):
    vote: str = Field(..., pattern="^(yes|no)$")


def _vote_key_from_headers(request: Request) -> Optional[str]:
    key = request.headers.get("x-api-key")
    if not key:
        authz = request.headers.get("authorization") or ""
        if authz.lower().startswith("bearer "):
            key = authz.split(" ", 1)[1]
    return key


@router.get("/v1/web/vote")
async def web_vote(request: Request):
    """Public model-switch state (current model, votable models, open vote,
    switch progress, last result). With a valid API key header the response
    also carries the caller's cooldown/eligibility. Verifying the key here
    deliberately does NOT record usage -- polling must not keep users active."""
    _web_enabled()
    from common import model_vote

    kid = None
    key = _vote_key_from_headers(request)
    if key and (auth.AUTH_KEYS is None or auth.AUTH_KEYS.verify_key(key, "api_key")):
        kid = key_usage.key_id(key)
    return model_vote.state(kid)


def _vote_kid_required(request: Request) -> str:
    """Voting ALWAYS needs a real key -- even when auth is disabled."""
    key = _vote_key_from_headers(request)
    if not key:
        raise HTTPException(401, "Voting requires an API key.")
    if auth.AUTH_KEYS is not None and not auth.AUTH_KEYS.verify_key(key, "api_key"):
        raise HTTPException(401, "Invalid API key")
    return key_usage.key_id(key)


@router.post("/v1/web/vote/propose", dependencies=[Depends(auth.check_api_key)])
async def web_vote_propose(request: Request, data: VoteProposeRequest):
    """Propose a model switch (1/hour per key; alone -> instant win, else a
    majority vote opens). Admin keys bypass the cooldown."""
    _web_enabled()
    from common import model_vote

    kid = _vote_kid_required(request)
    key = _vote_key_from_headers(request)
    is_admin = auth.AUTH_KEYS is not None and auth.AUTH_KEYS.verify_key(key, "admin_key")
    try:
        return model_vote.propose(kid, data.model, is_admin=is_admin)
    except model_vote.VoteError as e:
        raise HTTPException(e.status, str(e)) from e


@router.post("/v1/web/vote/cast", dependencies=[Depends(auth.check_api_key)])
async def web_vote_cast(request: Request, data: VoteCastRequest):
    """Vote yes/no on the open proposal (snapshot-active users only)."""
    _web_enabled()
    from common import model_vote

    kid = _vote_kid_required(request)
    try:
        return model_vote.cast(kid, data.vote == "yes")
    except model_vote.VoteError as e:
        raise HTTPException(e.status, str(e)) from e


@router.post("/v1/web/admin/switch", dependencies=[Depends(check_admin_key)])
async def admin_switch_model(data: VoteProposeRequest):
    """Unlimited on-the-fly admin switch: cancels any open vote, aborts
    in-flight jobs, loads the target model in-process (no restart)."""
    _web_enabled()
    from common import model_vote

    try:
        return model_vote.admin_switch(data.model)
    except model_vote.VoteError as e:
        raise HTTPException(e.status, str(e)) from e


@router.post("/v1/web/admin/vote/cancel", dependencies=[Depends(check_admin_key)])
async def admin_cancel_vote():
    """Cancel the open model-switch proposal."""
    _web_enabled()
    from common import model_vote

    try:
        return model_vote.admin_cancel()
    except model_vote.VoteError as e:
        raise HTTPException(e.status, str(e)) from e


class ModelConfigRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=128)
    yaml: str = Field("", max_length=200000)


@router.get("/v1/web/admin/model_config", dependencies=[Depends(check_admin_key)])
async def admin_get_model_config(model: str):
    """Per-model load config: saved tabby_config.yml (if any), the live server
    config as a YAML starting point, and the effective merged settings."""
    _web_enabled()
    from common import model_vote

    if model not in model_vote.votable_models():
        raise HTTPException(404, f"Unknown model '{model}'.")
    return model_vote.model_config_info(model)


@router.post("/v1/web/admin/model_config", dependencies=[Depends(check_admin_key)])
async def admin_set_model_config(data: ModelConfigRequest):
    """Save (or remove, when yaml is empty) a model's tabby_config.yml.
    Switches load the server config first with these overrides on top;
    community votes require a saved config, admin switches do not."""
    _web_enabled()
    from common import model_vote

    try:
        return model_vote.save_model_config(data.model, data.yaml)
    except model_vote.VoteError as e:
        raise HTTPException(e.status, str(e)) from e
