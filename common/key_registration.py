"""API-key registration with MANUAL admin approval + anti-bot measures.

Flow:
  1. POST /v1/web/register/challenge -> {challenge_id, seed, bits} (rate-limited).
  2. Client solves sha256(f"{seed}:{nonce}") with `bits` leading zero bits
     (hashcash-style proof-of-work; cheap for one human, expensive for a bot
     farm), then POST /v1/web/register with the form + nonce.
  3. Submission passes: PoW (one-time, IP-bound, 10-min TTL), honeypot empty,
     minimum fill time, per-IP daily cap, global pending cap, username rules.
     Returns {id, claim_token} -- the claim token is shown ONCE; only its
     sha256 hash is stored.
  4. Admin approves at /admin (or the admin API). Approval creates a TEXT-ONLY
     user key (allow_embeddings/rerank/vision = False) via common.auth.
  5. User POSTs /v1/web/register/claim with id + claim_token -> the key is
     revealed ONCE, then wiped from the registration record.

State persists to web_registrations.yml (atomic writes). IPs are stored only
as sha256 hashes. No raw key ever lives in a public response except the
one-time claim. X-Forwarded-For is honored ONLY when web.trust_proxy is true.
"""

import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from typing import List, Optional

from ruamel.yaml import YAML

from common.logger import xlogger
from common.tabby_config import config

_STORE_FILE = "web_registrations.yml"
_CHALLENGE_TTL = 600.0
_USERNAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{1,31}$")

_lock = threading.Lock()
_registrations: List[dict] = []
_challenges: dict = {}  # id -> {seed, bits, expires, ip_hash, used}
_loaded = False

# Sliding-window rate limiter buckets: name -> {key: [timestamps]}
_rate: dict = {}


class RegistrationError(Exception):
    """User-facing registration failure. status = HTTP status code."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------- rate limits


def rate_limit(name: str, key: str, limit: int, window_s: float):
    """Raise RegistrationError(429) when `key` exceeded `limit` hits in the
    window. In-memory (restart resets); never blocks legitimate single users."""
    now = time.time()
    bucket = _rate.setdefault(name, {})
    hits = [t for t in bucket.get(key, []) if now - t < window_s]
    if len(hits) >= limit:
        bucket[key] = hits
        raise RegistrationError("Too many requests. Try again later.", 429)
    hits.append(now)
    bucket[key] = hits
    # Opportunistic cleanup so buckets don't grow unbounded.
    if len(bucket) > 4096:
        for k in list(bucket):
            bucket[k] = [t for t in bucket[k] if now - t < window_s]
            if not bucket[k]:
                del bucket[k]


def client_ip(request) -> str:
    """Client IP for rate limiting. X-Forwarded-For ONLY behind a trusted proxy
    (web.trust_proxy); otherwise the socket address (spoof-proof)."""
    if config.web.trust_proxy:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _ip_hash(ip: str) -> str:
    return hashlib.sha256(ip.encode("utf8")).hexdigest()[:32]


# ---------------------------------------------------------------- persistence


def _load():
    global _loaded
    if _loaded:
        return
    try:
        yaml = YAML(typ=["rt", "safe"])
        with open(_STORE_FILE, "r", encoding="utf8") as f:
            data = yaml.load(f) or {}
        with _lock:
            _registrations.clear()
            for rec in data.get("registrations") or []:
                if isinstance(rec, dict) and rec.get("id"):
                    _registrations.append(dict(rec))
    except FileNotFoundError:
        pass
    except Exception as e:
        xlogger.warning(
            f"[registration] store load failed ({type(e).__name__}: {e}); starting fresh"
        )
    _loaded = True


def _persist():
    """Atomic write of the registration store (caller holds _lock)."""
    try:
        yaml = YAML(typ=["rt", "safe"])
        tmp = _STORE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf8") as f:
            yaml.dump({"registrations": _registrations}, f)
        os.replace(tmp, _STORE_FILE)
    except Exception as e:
        xlogger.warning(f"[registration] persist failed ({type(e).__name__}: {e})")


def reset_for_tests():
    """Test hook: drop all state (registrations, challenges, rate buckets)."""
    global _loaded
    with _lock:
        _registrations.clear()
        _challenges.clear()
        _rate.clear()
    _loaded = True


# ---------------------------------------------------------------- proof-of-work


def issue_challenge(ip: str) -> dict:
    _load()
    rate_limit("challenge", _ip_hash(ip), 10, 3600)
    bits = int(config.web.pow_bits or 18)
    cid = secrets.token_hex(8)
    seed = secrets.token_hex(16)
    with _lock:
        # Reap expired challenges.
        now = time.time()
        for k in list(_challenges):
            if _challenges[k]["expires"] < now:
                del _challenges[k]
        _challenges[cid] = {
            "seed": seed, "bits": bits, "expires": now + _CHALLENGE_TTL,
            "ip_hash": _ip_hash(ip), "used": False,
        }
    return {"challenge_id": cid, "seed": seed, "bits": bits, "expires_in": int(_CHALLENGE_TTL)}


def _pow_ok(seed: str, nonce: str, bits: int) -> bool:
    if not isinstance(nonce, str) or len(nonce) > 64:
        return False
    digest = hashlib.sha256(f"{seed}:{nonce}".encode("utf8")).digest()
    # Count leading zero bits.
    zeros = 0
    for byte in digest:
        if byte == 0:
            zeros += 8
            if zeros >= bits:
                return True
            continue
        zeros += 8 - byte.bit_length()
        break
    return zeros >= bits


def _consume_challenge(cid: str, nonce: str, ip: str):
    with _lock:
        ch = _challenges.get(cid)
        if ch is None or ch["used"] or ch["expires"] < time.time():
            raise RegistrationError("Challenge expired or already used. Request a new one.")
        if ch["ip_hash"] != _ip_hash(ip):
            raise RegistrationError("Challenge was issued to a different client.")
        if not _pow_ok(ch["seed"], nonce, ch["bits"]):
            raise RegistrationError("Proof-of-work verification failed.")
        ch["used"] = True


# ---------------------------------------------------------------- submission


def submit_registration(ip: str, username: str, contact: str, nonce: str,
                        challenge_id: str, honeypot: str, fill_ms: int) -> dict:
    _load()
    w = config.web
    if not w.registration_enable:
        raise RegistrationError("Registration is disabled on this server.", 403)
    if honeypot:  # hidden field humans never fill
        raise RegistrationError("Submission rejected.")
    if int(fill_ms or 0) < int(w.min_fill_ms or 0):
        raise RegistrationError("Submission too fast. Please take a moment to fill the form.")

    username = (username or "").strip()
    contact = (contact or "").strip()
    if not _USERNAME_RE.match(username):
        raise RegistrationError(
            "Username must be 2-32 characters: letters, digits, spaces, _ . -"
        )
    if len(contact) > 64:
        raise RegistrationError("Contact handle too long (max 64 characters).")

    iph = _ip_hash(ip)
    rate_limit("register", iph, int(w.registrations_per_ip_per_day or 3), 86400)
    _consume_challenge(challenge_id, nonce, ip)

    with _lock:
        pending = [r for r in _registrations if r["status"] == "pending"]
        if len(pending) >= int(w.max_pending_registrations or 25):
            raise RegistrationError(
                "The registration queue is full. Please try again later or join the Discord.",
                429,
            )
        # One LIVE registration per username (pending or approved-unclaimed).
        # Denied names are reusable; claimed names are reusable too once the key
        # is gone (the key-store check below blocks names held by live keys).
        for r in _registrations:
            if r["user"].lower() == username.lower() and r["status"] in (
                "pending", "approved"
            ):
                raise RegistrationError("That username is already registered.")
        # Also reject usernames already held by an existing user key.
        import common.auth as auth
        if auth.AUTH_KEYS is not None:
            for uk in auth.AUTH_KEYS.user_keys:
                if (uk.user or "").lower() == username.lower():
                    raise RegistrationError("That username is already registered.")

        rid = secrets.token_hex(6)
        claim_token = secrets.token_urlsafe(32)
        rec = {
            "id": rid,
            "user": username,
            "contact": contact,
            "created": time.time(),
            "ip_hash": iph,
            # Registrant IP: stored at submit, written to the key at approval,
            # never updated/deleted afterwards (admin-only visibility).
            "ip": ip,
            "claim_hash": hashlib.sha256(claim_token.encode("utf8")).hexdigest(),
            "status": "pending",
            "key": None,
            "reviewed": None,
            "note": "",
        }
        _registrations.append(rec)
        _persist()
    xlogger.info(f"[registration] new request {rid} from user '{username}' (awaiting approval)")
    from common.notify import notify
    notify("registration", "New API key registration",
           f"User '{username}' requested a key (id {rid}). Approve at /admin.",
           tags=["key", "bust_in_silhouette"])
    return {"id": rid, "claim_token": claim_token}


def registration_status(rid: str) -> dict:
    """Public status lookup by id. Minimal fields only -- no contact, no IP,
    no key material."""
    _load()
    with _lock:
        for r in _registrations:
            if r["id"] == rid:
                return {"id": rid, "status": r["status"], "user": r["user"]}
    raise RegistrationError("Registration not found.", 404)


def claim_key(rid: str, claim_token: str, ip: str) -> dict:
    """One-time key reveal. Constant-time claim comparison; the key is wiped
    from the store after a successful claim."""
    _load()
    rate_limit("claim", _ip_hash(ip), 10, 600)
    if not isinstance(claim_token, str) or len(claim_token) > 128:
        raise RegistrationError("Invalid claim token.")
    token_hash = hashlib.sha256(claim_token.encode("utf8")).hexdigest()
    with _lock:
        for r in _registrations:
            if r["id"] != rid:
                continue
            if not hmac.compare_digest(r["claim_hash"], token_hash):
                raise RegistrationError("Invalid claim token.", 403)
            if r["status"] == "pending":
                raise RegistrationError("Not approved yet. An admin must approve your request.", 409)
            if r["status"] == "denied":
                raise RegistrationError("This request was denied.", 403)
            if r["status"] == "claimed" or not r.get("key"):
                raise RegistrationError("This key was already claimed.", 410)
            key = r["key"]
            r["key"] = None
            r["status"] = "claimed"
            r["claimed"] = time.time()
            _persist()
            return {"id": rid, "key": key, "user": r["user"]}
    raise RegistrationError("Registration not found.", 404)


# ---------------------------------------------------------------- admin ops


def _audit_ip(uk, ip):
    """Append-only audit of the registrant IP bound to a key. Never rewritten or
    pruned -- survives unused-key auto-removal. The raw key is NOT written; the
    sha256 id joins it to api_tokens.yml / key_usage.yml."""
    if not ip:
        return
    try:
        import json

        with open("key_ip_audit.jsonl", "a", encoding="utf8") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "event": "approved",
                "user": uk.user,
                "key_id": hashlib.sha256(uk.key.encode("utf8")).hexdigest()[:32],
                "ip": ip,
            }) + "\n")
    except Exception as e:
        xlogger.warning(f"[registration] IP audit append failed ({type(e).__name__}: {e})")


def list_registrations() -> List[dict]:
    """Admin view. Never includes claim hashes or unclaimed keys."""
    _load()
    with _lock:
        return [
            {k: r.get(k) for k in ("id", "user", "contact", "created", "status",
                                   "reviewed", "note", "ip_hash", "ip")}
            for r in _registrations
        ]


def approve(rid: str) -> dict:
    """Create a TEXT-ONLY user key for an approved registration. The key is
    stored until the requester claims it once."""
    _load()
    import common.auth as auth

    if auth.DISABLE_AUTH or auth.AUTH_KEYS is None:
        raise RegistrationError("Auth is disabled; no key store to approve into.", 400)
    with _lock:
        for r in _registrations:
            if r["id"] != rid:
                continue
            if r["status"] != "pending":
                raise RegistrationError(f"Registration is already {r['status']}.", 409)
            try:
                uk = auth.add_user_key(
                    r["user"], allow_embeddings=False, allow_rerank=False,
                    allow_vision=False, allow_tts=False, allow_comfyui=False,
                    ip=r.get("ip"),
                )
            except ValueError as e:
                raise RegistrationError(str(e)) from e
            r["status"] = "approved"
            r["key"] = uk.key
            r["reviewed"] = time.time()
            _persist()
            _audit_ip(uk, r.get("ip"))
            xlogger.info(f"[registration] approved {rid} (user '{r['user']}')")
            return {"id": rid, "status": "approved", "user": r["user"]}
    raise RegistrationError("Registration not found.", 404)


def deny(rid: str, note: str = "") -> dict:
    _load()
    with _lock:
        for r in _registrations:
            if r["id"] != rid:
                continue
            if r["status"] != "pending":
                raise RegistrationError(f"Registration is already {r['status']}.", 409)
            r["status"] = "denied"
            r["reviewed"] = time.time()
            r["note"] = (note or "")[:200]
            _persist()
            xlogger.info(f"[registration] denied {rid} (user '{r['user']}')")
            return {"id": rid, "status": "denied"}
    raise RegistrationError("Registration not found.", 404)


def remove(rid: str) -> dict:
    """Admin: delete a single registration record (any status) — e.g. spam.
    Does NOT touch an already-issued user key; use the Keys tab for that."""
    _load()
    with _lock:
        for i, r in enumerate(_registrations):
            if r["id"] == rid:
                _registrations.pop(i)
                _persist()
                xlogger.info(f"[registration] removed {rid} (user '{r.get('user')}')")
                return {"id": rid, "removed": True}
    raise RegistrationError("Registration not found.", 404)


def clear_processed() -> dict:
    """Admin: delete all non-pending records (approved/claimed/denied) in one
    shot. Pending requests are kept so legitimate sign-ups are not lost."""
    _load()
    with _lock:
        before = len(_registrations)
        _registrations[:] = [r for r in _registrations if r["status"] == "pending"]
        removed = before - len(_registrations)
        if removed:
            _persist()
            xlogger.info(f"[registration] cleared {removed} processed record(s)")
        return {"removed": removed}


def prune(max_age_s: float = 30 * 86400):
    """Drop denied/claimed records older than max_age_s (default 30 days).
    Pending and approved-unclaimed records are never pruned."""
    _load()
    cutoff = time.time() - max_age_s
    with _lock:
        before = len(_registrations)
        _registrations[:] = [
            r for r in _registrations
            if r["status"] in ("pending", "approved") or r.get("reviewed", 0) > cutoff
        ]
        if len(_registrations) != before:
            _persist()
