"""Community model switching with votes (web UI: landing, admin, chat).

Rules (user-ordered 2026-12-18):
- Admin: switch at any time, no limits (aborts in-flight jobs).
- API-key user: propose a switch once per web.vote_cooldown (default 1 h).
  If no OTHER user is active (web.vote_active_window, default 10 min) the
  proposal wins immediately. Otherwise a vote opens: a strict majority of
  the active-user snapshot (proposer included, auto-yes) must vote yes
  within web.vote_duration (default 5 min) or the proposal expires.
  Only users in the snapshot may vote. Anonymous visitors never vote.
- The switch itself is ON THE FLY: common.model.load_model_gen unloads the
  old container (TP workers included) and loads the new one in-process --
  no server restart. Vote switches drain jobs up to a cap first; a failed
  load rolls back to the previous model.

All state lives in memory (resets on restart); every mutation runs in the
event loop, so no extra locking is needed. Expiry is evaluated lazily on
every state access -- clients poll, so no background task is required.
"""

import asyncio
import io
import json
import pathlib
import time
from typing import Dict, Optional

from ruamel.yaml import YAML

from common import key_usage
from common.logger import xlogger
from common.tabby_config import config
from common.utils import deep_merge_dict, unwrap

# Graceful drain cap for vote-driven switches before stragglers are aborted.
VOTE_DRAIN_CAP_S = 60.0

_proposal: Optional[dict] = None
_last_result: Optional[dict] = None
_switch: Optional[dict] = None
_cooldown: Dict[str, float] = {}
_last_model_name: Optional[str] = None


class VoteError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _model_root() -> pathlib.Path:
    return pathlib.Path(config.model.model_dir).resolve()


def _aux_dirs() -> set:
    """Configured draft/embedding/rerank/vision model dirs (not votable)."""
    out = set()
    pairs = [
        (config.draft_model.draft_model_dir, config.draft_model.draft_model_name),
        (config.embeddings.embedding_model_dir, config.embeddings.embedding_model_name),
        (config.rerank.rerank_model_dir, config.rerank.rerank_model_name),
        (config.vision.vision_model_dir, config.vision.vision_model_name),
    ]
    for d, n in pairs:
        if d and n:
            out.add((pathlib.Path(d) / n).resolve())
    return out


_models_cache = {"ts": 0.0, "names": None, "configured": None}


def invalidate_models_cache():
    _models_cache.update(ts=0.0, names=None, configured=None)


def votable_models() -> list:
    """Loadable main-model directory names (aux models excluded).
    Cached briefly -- every web client polls this."""
    now = time.monotonic()
    if _models_cache["names"] is not None and now - _models_cache["ts"] < 10:
        return _models_cache["names"]
    root = _model_root()
    names = []
    if root.is_dir():
        aux = _aux_dirs()
        for p in sorted(root.iterdir()):
            if not p.is_dir() or p.resolve() in aux:
                continue
            cfg = p / "config.json"
            if not cfg.exists():
                continue
            try:
                mtype = json.loads(cfg.read_text(encoding="utf8")).get("model_type", "")
            except Exception:
                continue
            if mtype in ("embedding_gemma2", "deberta-v2"):
                continue
            names.append(p.name)
    _models_cache.update(
        ts=now, names=names,
        configured=[n for n in names if (root / n / "tabby_config.yml").is_file()],
    )
    return names


def configured_models() -> list:
    """Votable models with a saved per-model tabby_config.yml."""
    votable_models()
    return _models_cache["configured"] or []


# ---------------------------------------------------------------- per-model configs


def _config_path(model_name: str) -> pathlib.Path:
    return _model_root() / model_name / "tabby_config.yml"


def has_custom_config(model_name: str) -> bool:
    return _config_path(model_name).is_file()


def _read_model_config(model_name: str) -> dict:
    """The model:/draft_model: sections of a model's tabby_config.yml."""
    path = _config_path(model_name)
    if not path.is_file():
        return {}
    try:
        data = unwrap(YAML(typ="safe").load(path.read_text(encoding="utf8")), {})
    except Exception as e:
        xlogger.warning(f"[model-vote] unreadable tabby_config.yml for {model_name}: {e}")
        return {}
    out = {}
    for section in ("model", "draft_model"):
        sec = unwrap(data.get(section), {})
        if isinstance(sec, dict) and sec:
            out[section] = sec
    return out


def switch_kwargs(model_name: str) -> dict:
    """Load kwargs for a switch: the LIVE server config as baseline (exactly
    what startup passes, main.py) with the model's tabby_config.yml layered on
    top. Without the baseline a swap would load with hardcoded container
    defaults (TP off, auto split, no drafter) instead of the tuned config.
    None values in the override DO win (deep_merge_dict) -- that is how a
    model disables e.g. drafting (draft_mode/draft_model_name: null)."""
    kwargs = config.model.model_dump(exclude_none=True)
    kwargs["draft_model"] = config.draft_model.model_dump(exclude_none=True)
    override = _read_model_config(model_name)
    if override.get("model"):
        kwargs = deep_merge_dict(kwargs, override["model"])
    if override.get("draft_model"):
        kwargs["draft_model"] = deep_merge_dict(
            unwrap(kwargs.get("draft_model"), {}), override["draft_model"]
        )
    return kwargs


def _baseline_config() -> dict:
    """Server config as a per-model starting point (path identifiers stripped
    -- they belong to the load call, not the tuning)."""
    model = config.model.model_dump(exclude_none=True)
    for key in ("model_dir", "model_name"):
        model.pop(key, None)
    out = {"model": model}
    draft = config.draft_model.model_dump(exclude_none=True)
    if draft:
        out["draft_model"] = draft
    return out


def _yaml_dump(data: dict) -> str:
    yaml = YAML()
    yaml.default_flow_style = False
    buf = io.StringIO()
    yaml.dump(data, buf)
    return buf.getvalue()


def _config_summary(model_name: str) -> dict:
    """Effective load settings after baseline + override merge (for the UI)."""
    kw = switch_kwargs(model_name)
    draft = unwrap(kw.get("draft_model"), {})
    split = kw.get("gpu_split") or []
    drafter = draft.get("draft_model_name") or ""
    mode = unwrap(draft.get("draft_mode"), "model")
    if drafter:
        draft_txt = f"{mode}: {drafter}"
    elif mode in ("mtp", "dflash", "eagle"):
        draft_txt = f"{mode} (builtin)"
    else:
        draft_txt = "off"
    return {
        "tensor_parallel": bool(kw.get("tensor_parallel")),
        "gpu_split": split,
        "gpu_split_auto": bool(unwrap(kw.get("gpu_split_auto"), True)) and not split,
        "cache_size": kw.get("cache_size"),
        "max_batch_size": kw.get("max_batch_size", 1),
        "draft": draft_txt,
    }


def model_config_info(model_name: str) -> dict:
    path = _config_path(model_name)
    return {
        "model": model_name,
        "exists": path.is_file(),
        "yaml": path.read_text(encoding="utf8") if path.is_file() else "",
        "baseline_yaml": _yaml_dump(_baseline_config()),
        "summary": _config_summary(model_name),
    }


def save_model_config(model_name: str, text: str) -> dict:
    """Validate + atomically write a model's tabby_config.yml (empty = remove).
    Admin-only at the router; the name must be a real votable model dir."""
    if model_name not in votable_models():
        raise VoteError(f"Unknown model '{model_name}'.", 404)
    path = _config_path(model_name)
    stripped = text.strip()
    if not stripped:
        if path.exists():
            path.unlink()
            xlogger.info(f"[model-vote] removed per-model config for {model_name}")
        invalidate_models_cache()
        return state()
    try:
        data = YAML(typ="safe").load(stripped)
    except Exception as e:
        raise VoteError(f"Invalid YAML: {e}", 400)
    if not isinstance(data, dict):
        raise VoteError(
            "Config must be a YAML mapping with 'model:' and/or 'draft_model:' sections.", 400
        )
    bad = set(data.keys()) - {"model", "draft_model"}
    if bad:
        raise VoteError(
            f"Unsupported top-level keys: {', '.join(sorted(map(str, bad)))}. "
            "Only 'model:' and 'draft_model:' are allowed.", 400
        )
    for sec in data.values():
        if sec is not None and not isinstance(sec, dict):
            raise VoteError("Each section ('model:', 'draft_model:') must be a mapping.", 400)
    tmp = path.with_name("tabby_config.yml.tmp")
    tmp.write_text(stripped + "\n", encoding="utf8")
    tmp.replace(path)
    invalidate_models_cache()
    xlogger.info(f"[model-vote] saved per-model config for {model_name}")
    return state()


def current_model_name() -> Optional[str]:
    from common import model as common_model

    if common_model.container is not None:
        name = common_model.container.model_dir.name
        global _last_model_name
        _last_model_name = name
        return name
    return _last_model_name


def _key_labels() -> Dict[str, str]:
    """key_id -> user label for every known key (user keys + legacy)."""
    import common.auth as auth

    labels = {}
    if auth.AUTH_KEYS is None:
        return labels
    for uk in auth.AUTH_KEYS.user_keys:
        labels[key_usage.key_id(uk.key)] = uk.user or "(unnamed)"
    if auth.AUTH_KEYS.api_key:
        labels.setdefault(key_usage.key_id(auth.AUTH_KEYS.api_key), "api")
    if auth.AUTH_KEYS.admin_key:
        labels.setdefault(key_usage.key_id(auth.AUTH_KEYS.admin_key), "admin")
    return labels


def _expire():
    global _proposal, _last_result
    if _proposal and time.time() >= _proposal["expires"]:
        _last_result = {
            "kind": "expired",
            "target": _proposal["target"],
            "at": time.time(),
        }
        xlogger.info(f"[model-vote] proposal for {_proposal['target']} expired")
        _proposal = None


def _resolve_won(kind: str):
    global _proposal, _last_result
    target = _proposal["target"]
    _proposal = None
    _last_result = {"kind": kind, "target": target, "at": time.time()}
    xlogger.info(f"[model-vote] {kind}: switching to {target}")
    _start_switch(target, VOTE_DRAIN_CAP_S, kind)


def state(kid: Optional[str] = None) -> dict:
    """Public vote state (+ per-key section when a key id is supplied)."""
    _expire()
    labels = _key_labels()
    prop = None
    if _proposal:
        yes = sum(1 for v in _proposal["votes"].values() if v)
        prop = {
            "target": _proposal["target"],
            "proposer": labels.get(_proposal["proposer"], "?"),
            "yes": yes,
            "needed": _proposal["needed"],
            "voters": [labels.get(k, "?") for k in _proposal["voters"]],
            "expires_in": max(0, int(_proposal["expires"] - time.time())),
        }
    you = None
    if kid:
        cd = _cooldown.get(kid, 0) + float(config.web.vote_cooldown or 0) - time.time()
        you = {
            "cooldown_remaining": max(0, int(cd)),
            "eligible": bool(_proposal and kid in _proposal["voters"]),
            "voted": bool(_proposal and kid in _proposal["votes"]),
        }
    return {
        "enabled": bool(config.web.vote_enable),
        "current_model": current_model_name(),
        "models": votable_models(),
        "configured": configured_models(),
        "proposal": prop,
        "switching": dict(_switch) if _switch else None,
        "last_result": dict(_last_result) if _last_result else None,
        "you": you,
    }


def propose(kid: str, model_name: str, is_admin: bool = False) -> dict:
    global _proposal
    _expire()
    if not config.web.vote_enable:
        raise VoteError("Community model switching is disabled on this server.", 403)
    if _switch:
        raise VoteError("A model switch is already in progress.", 409)
    if _proposal:
        raise VoteError("A vote is already in progress — wait for it to resolve.", 409)
    if model_name not in votable_models():
        raise VoteError(f"Unknown model '{model_name}'.", 404)
    if model_name == current_model_name():
        raise VoteError(f"'{model_name}' is already the loaded model.")
    if not is_admin and not has_custom_config(model_name):
        raise VoteError(
            f"'{model_name}' has no custom load config yet — an admin must prepare it "
            "before the community can switch to it.", 403
        )
    if not is_admin:
        cd = float(config.web.vote_cooldown or 0)
        remaining = _cooldown.get(kid, 0) + cd - time.time()
        if remaining > 0:
            raise VoteError(
                f"You can propose another switch in {int(remaining // 60) + 1} min.", 429
            )

    voters = key_usage.active_key_ids(float(config.web.vote_active_window or 600))
    voters[kid] = time.time()  # the proposer is always part of the snapshot
    _cooldown[kid] = time.time()

    if len(voters) == 1:
        # Nobody else active -> immediate win.
        _proposal = {
            "target": model_name,
            "proposer": kid,
            "voters": voters,
            "votes": {kid: True},
            "needed": 1,
            "expires": time.time() + float(config.web.vote_duration or 300),
        }
        _resolve_won("won")
    else:
        _proposal = {
            "target": model_name,
            "proposer": kid,
            "voters": voters,
            "votes": {kid: True},
            "needed": len(voters) // 2 + 1,
            "expires": time.time() + float(config.web.vote_duration or 300),
        }
        xlogger.info(
            f"[model-vote] proposal: {model_name} by {_key_labels().get(kid, '?')} "
            f"({len(voters)} active users, {_proposal['needed']} yes needed)"
        )
    return state(kid)


def cast(kid: str, yes: bool) -> dict:
    global _proposal, _last_result
    _expire()
    if not _proposal:
        raise VoteError("No vote is in progress.", 404)
    if kid not in _proposal["voters"]:
        raise VoteError("Only users active when the vote opened can vote.", 403)
    _proposal["votes"][kid] = bool(yes)
    yes_n = sum(1 for v in _proposal["votes"].values() if v)
    undecided = len(_proposal["voters"]) - len(_proposal["votes"])
    if yes_n >= _proposal["needed"]:
        _resolve_won("won")
    elif yes_n + undecided < _proposal["needed"]:
        # Majority is mathematically out of reach -> resolve early.
        target = _proposal["target"]
        _proposal = None
        _last_result = {"kind": "rejected", "target": target, "at": time.time()}
        xlogger.info(f"[model-vote] proposal for {target} rejected (majority unreachable)")
    return state(kid)


def admin_switch(model_name: str) -> dict:
    """Unlimited admin switch: cancels any vote, aborts jobs, loads now."""
    global _proposal, _last_result
    _expire()
    if _switch:
        raise VoteError("A model switch is already in progress.", 409)
    if model_name not in votable_models():
        raise VoteError(f"Unknown model '{model_name}'.", 404)
    if model_name == current_model_name():
        raise VoteError(f"'{model_name}' is already the loaded model.")
    if _proposal:
        _last_result = {"kind": "cancelled", "target": _proposal["target"], "at": time.time()}
        _proposal = None
    _start_switch(model_name, 0.0, "admin")
    return state()


def admin_cancel() -> dict:
    global _proposal, _last_result
    _expire()
    if not _proposal:
        raise VoteError("No vote is in progress.", 404)
    _last_result = {"kind": "cancelled", "target": _proposal["target"], "at": time.time()}
    _proposal = None
    xlogger.info("[model-vote] proposal cancelled by admin")
    return state()


def _start_switch(target: str, drain_cap: float, kind: str):
    global _switch
    _switch = {
        "phase": "draining",
        "target": target,
        "loaded": 0,
        "total": 0,
        "started": time.time(),
    }
    asyncio.create_task(_run_switch(target, drain_cap, kind))


async def _run_switch(target: str, drain_cap: float, kind: str):
    global _switch, _last_result, _last_model_name
    from common import model as common_model

    old = current_model_name()
    try:
        if common_model.container is not None:
            wait_jobs = getattr(common_model.container, "wait_for_jobs", None)
            if drain_cap > 0 and wait_jobs is not None:
                try:
                    await asyncio.wait_for(wait_jobs(), timeout=drain_cap)
                except asyncio.TimeoutError:
                    xlogger.warning(
                        f"[model-vote] drain cap ({drain_cap:.0f}s) reached — "
                        "aborting remaining jobs for the switch"
                    )
            # skip_wait aborts any stragglers; after a clean drain it is a no-op.
            await common_model.unload_model(skip_wait=True)

        _switch["phase"] = "loading"
        path = _model_root() / target
        async for module, modules, _mtype in common_model.load_model_gen(
            path, **switch_kwargs(target)
        ):
            _switch["loaded"] = module
            _switch["total"] = modules
        _last_model_name = target
        _last_result = {"kind": kind, "target": target, "at": time.time()}
        xlogger.info(f"[model-vote] switch complete: now serving {target}")
    except Exception as e:
        xlogger.error(f"[model-vote] switch to {target} FAILED: {type(e).__name__}: {e}")
        _last_result = {
            "kind": "failed",
            "target": target,
            "error": f"{type(e).__name__}: {e}",
            "at": time.time(),
        }
        if old and old != target:
            try:
                _switch["phase"] = "rollback"
                _switch["target"] = old
                async for module, modules, _mtype in common_model.load_model_gen(
                    _model_root() / old, **switch_kwargs(old)
                ):
                    _switch["loaded"] = module
                    _switch["total"] = modules
                _last_model_name = old
                _last_result["rolled_back"] = True
                xlogger.info(f"[model-vote] rolled back to {old}")
            except Exception as e2:
                _last_result["rollback_error"] = f"{type(e2).__name__}: {e2}"
                xlogger.error(f"[model-vote] ROLLBACK FAILED: {e2}")
    finally:
        _switch = None