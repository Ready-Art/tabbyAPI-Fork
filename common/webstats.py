"""Live server statistics for the built-in landing page (/v1/web/*).

A 2 s background sampler keeps a 1 h ring buffer of compact samples (CPU, RAM,
per-GPU utilization/VRAM, combined generation T/s, rolling prefill T/s, slot
activity, queue depth/wait, KV-cache free %, prompt-cache RAM/disk fill %,
requests/min, draft acceptance). Completion metrics are hooked from the exl2
backend's finish chunk. Everything degrades gracefully when a subsystem is
absent (no model loaded, no GPUs visible, non-fork backend).

Public by design: samples carry NO keys, usernames, prompts, IPs or paths.
"""

import asyncio
import collections
import os
import re
import shutil
import subprocess
import threading
import time
from typing import List, Optional

import psutil

from common.logger import xlogger
from common.tabby_config import config

_INTERVAL = 2.0
_HISTORY_LEN = 1800  # 1 hour at 2 s
_MAX_POINTS = 600  # downsample cap for the initial history payload

_history: collections.deque = collections.deque(maxlen=_HISTORY_LEN)
_completions: collections.deque = collections.deque(maxlen=512)
_lock = threading.Lock()
_totals = {"requests": 0, "gen_tokens": 0, "prompt_tokens": 0, "new_prompt_tokens": 0}
_start_time = time.time()
_prev_gen_total = None  # (monotonic ts, completed+live gen tokens)
_gpu_cache = {"ts": 0.0, "gpus": None, "backoff_until": 0.0}
_kv_warned = False


# ---------------------------------------------------------------- completions


def record_completion(metrics: dict):
    """Hook from the backend's finish chunk (handle_finish_chunk)."""
    try:
        rec = {
            "ts": time.time(),
            "prompt_tokens": int(metrics.get("prompt_tokens") or 0),
            "cached_tokens": float(metrics.get("cached_tokens") or 0),
            "gen_tokens": int(metrics.get("gen_tokens") or 0),
            "prompt_time": float(metrics.get("prompt_time") or 0),
            "gen_time": float(metrics.get("gen_time") or 0),
            "queue_time": float(metrics.get("queue_time") or 0),
            "draft_accept": metrics.get("draft_accept"),
            "draft_reject": metrics.get("draft_reject"),
        }
        with _lock:
            _completions.append(rec)
            _totals["requests"] += 1
            _totals["gen_tokens"] += rec["gen_tokens"]
            _totals["prompt_tokens"] += rec["prompt_tokens"]
            _totals["new_prompt_tokens"] += max(0, rec["prompt_tokens"] - rec["cached_tokens"])
    except Exception:
        pass  # stats must never break a generation


def _rolling(comps: List[dict]):
    """Token-weighted prefill T/s, avg queue wait, requests/min, acceptance."""
    now = time.time()
    recent = [c for c in comps if now - c["ts"] <= 120]
    pf_tokens = sum(max(0, c["prompt_tokens"] - c["cached_tokens"]) for c in recent)
    pf_time = sum(c["prompt_time"] for c in recent if c["prompt_time"] > 0)
    prefill_tps = round(pf_tokens / pf_time, 1) if pf_time > 0.5 else 0.0
    last50 = comps[-50:]
    wait_avg = (
        round(sum(c["queue_time"] for c in last50) / len(last50), 2) if last50 else 0.0
    )
    rpm = sum(1 for c in comps if now - c["ts"] <= 60)
    acc = sum(c["draft_accept"] or 0 for c in recent)
    rej = sum(c["draft_reject"] or 0 for c in recent)
    accept_pct = round(100.0 * acc / (acc + rej), 1) if (acc + rej) > 0 else None
    return prefill_tps, wait_avg, rpm, accept_pct


# ---------------------------------------------------------------- probes


def _probe_gpus():
    now = time.monotonic()
    if now < _gpu_cache["backoff_until"]:
        return _gpu_cache["gpus"]
    if _gpu_cache["gpus"] is not None and now - _gpu_cache["ts"] < 1.5:
        return _gpu_cache["gpus"]
    exe = shutil.which("nvidia-smi")
    if not exe:
        _gpu_cache["backoff_until"] = now + 60
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
        )
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append({
                    "i": int(parts[0]),
                    "util": float(parts[1]),
                    "vu": float(parts[2]),
                    "vt": float(parts[3]),
                })
        _gpu_cache.update(ts=now, gpus=gpus or None)
        return _gpu_cache["gpus"]
    except Exception:
        _gpu_cache["backoff_until"] = now + 30
        return _gpu_cache["gpus"]


def _generator_state():
    """Slot/queue/KV/cold-store reads from the live container. Race-tolerant:
    every read is guarded; a torn read just yields a slightly stale sample."""
    from common import model

    out = {
        "loaded": False, "busy": 0, "slots": 0, "queue": 0, "wait_max": 0.0,
        "gen_live": 0, "kv_free": None, "ram_cache": None, "disk_cache": None,
        "ram_cache_mb": None, "disk_cache_mb": None, "cold_v2": False,
    }
    c = model.container
    if c is None or not getattr(c, "loaded", False):
        return out
    out["loaded"] = True
    gen = getattr(c, "generator", None)
    if gen is None:
        return out

    slots_total = int(getattr(gen, "max_batch", 0) or getattr(c, "max_batch_size", 1) or 1)
    out["slots"] = slots_total
    busy = 0
    gen_live = 0
    queued = 0
    wait_max = 0.0
    try:
        if hasattr(gen, "_batch_slots"):
            slots = gen._batch_slots
            busy = sum(1 for s in slots if s.active or s.job is not None)
            for s in slots:
                st = s.state
                if st is not None:
                    gen_live += int(st.new_tokens)
            bq = getattr(gen, "_bq", None)
            if bq is not None:
                queued = bq.qsize()
                items = list(bq.queue)
                if items:
                    wait_max = max(
                        0.0, time.perf_counter() - min(j.time_enqueue for j in items)
                    )
        else:
            job = getattr(gen, "_current_job", None)
            if job is not None and not getattr(job, "_finished", False):
                busy = 1
            q = getattr(gen, "_queue", None)
            if q is not None:
                queued = q.qsize()
            prog = getattr(gen, "_scalar_progress", None)
            if prog is not None:
                gen_live += int(prog[0])
        queued += sum(v[1] for v in getattr(gen, "_admission_reservations", {}).values())
    except Exception:
        pass
    out.update(busy=busy, queue=queued, wait_max=round(wait_max, 2), gen_live=gen_live)

    # KV cache fill: sum of per-row positions over (per-slot context x slots).
    # Unified paged pool: the denominator is the shared pool_tokens budget, and
    # kv_pool reports lineage / arena occupancy.
    try:
        cache = getattr(c, "cache", None)
        seq = getattr(cache, "seq_lens", None)
        cfg = getattr(c, "config", None)
        per_slot = int(getattr(cfg, "max_seq_len", 0) or 0)
        if getattr(cache, "paged", False):
            pool_tokens = int(getattr(cache, "pool_tokens", 0) or 0)
            if seq is not None and pool_tokens > 0:
                vals = seq.tolist() if hasattr(seq, "tolist") else list(seq)
                used = int(sum(int(x) for x in vals))
                out["kv_free"] = round(max(0.0, min(100.0, 100.0 * (1 - used / pool_tokens))), 2)
            try:
                st = cache.stats()
                out["kv_pool"] = {
                    "lineages": st["lineages"], "idle": st["idle"],
                    "full": st["arenas"].get("full", {}),
                    "swa": st["arenas"].get("swa", {}),
                }
            except Exception:
                pass
        elif seq is not None and per_slot > 0:
            vals = seq.tolist() if hasattr(seq, "tolist") else list(seq)
            used = int(sum(int(x) for x in vals))
            denom = per_slot * slots_total
            if denom > 0:
                out["kv_free"] = round(max(0.0, min(100.0, 100.0 * (1 - used / denom))), 2)
    except Exception as e:
        global _kv_warned
        if not _kv_warned:
            _kv_warned = True
            xlogger.warning(f"[webstats] KV fill read failed ({type(e).__name__}: {e})")

    # Prompt-cache cold tiers (RAM / disk) fill. The V2 split store has no RAM
    # tier (cap 0); its disk_* fields report the HDD data-volume fill.
    try:
        cs = getattr(gen, "_cold_store", None)
        if cs is not None:
            out["cold_v2"] = getattr(cs, "meta_dir", None) is not None
            if getattr(cs, "cap", 0) > 0:
                out["ram_cache"] = round(100.0 * cs.total / cs.cap, 2)
                out["ram_cache_mb"] = [round(cs.total / 2**20, 1), round(cs.cap / 2**20, 1)]
            if getattr(cs, "disk_cap", 0) > 0:
                out["disk_cache"] = round(100.0 * cs.disk_total / cs.disk_cap, 2)
                out["disk_cache_mb"] = [
                    round(cs.disk_total / 2**20, 1), round(cs.disk_cap / 2**20, 1)
                ]
    except Exception:
        pass
    return out


def _collect():
    """One full sample. Runs in a worker thread (nvidia-smi + tensor reads)."""
    global _prev_gen_total
    cpu = psutil.cpu_percent(None)
    ram = psutil.virtual_memory().percent
    gpus = _probe_gpus()
    g = _generator_state()
    with _lock:
        comps = list(_completions)
        completed_gen = _totals["gen_tokens"]
    prefill_tps, wait_avg, rpm, accept = _rolling(comps)

    # Instantaneous combined gen T/s from the monotonic completed+live counter.
    now = time.monotonic()
    total = completed_gen + g["gen_live"]
    gen_tps = 0.0
    if _prev_gen_total is not None:
        pts, ptotal = _prev_gen_total
        dt = now - pts
        if dt > 0.2 and total >= ptotal:
            gen_tps = round((total - ptotal) / dt, 1)
    _prev_gen_total = (now, total)

    return {
        "ts": round(time.time(), 3),
        "cpu": round(cpu, 1),
        "ram": round(ram, 1),
        "gpus": gpus,
        "gen_tps": gen_tps,
        "prefill_tps": prefill_tps,
        "busy": g["busy"],
        "slots": g["slots"],
        "queue": g["queue"],
        "wait_avg": wait_avg,
        "wait_max": g["wait_max"],
        "kv_free": g["kv_free"],
        "ram_cache": g["ram_cache"],
        "disk_cache": g["disk_cache"],
        "ram_cache_mb": g["ram_cache_mb"],
        "disk_cache_mb": g["disk_cache_mb"],
        "cold_v2": g["cold_v2"],
        "rpm": rpm,
        "accept": accept,
        "loaded": g["loaded"],
    }


async def start_webstats_sampler():
    """Start the 2 s sampler. Returns the task (cancel at shutdown)."""
    psutil.cpu_percent(None)  # prime the non-blocking CPU counter

    async def _loop():
        while True:
            t0 = time.monotonic()
            try:
                sample = await asyncio.to_thread(_collect)
                _history.append(sample)
            except Exception as e:
                xlogger.warning(f"[webstats] sample failed ({type(e).__name__}: {e})")
            await asyncio.sleep(max(0.2, _INTERVAL - (time.monotonic() - t0)))

    return asyncio.create_task(_loop())


def snapshot(since: Optional[float] = None):
    """Samples for the page. since=None -> downsampled full history; otherwise
    only samples newer than the given unix timestamp (incremental polling)."""
    hist = list(_history)
    if since is not None:
        hist = [s for s in hist if s["ts"] > since]
    elif len(hist) > _MAX_POINTS:
        step = len(hist) / _MAX_POINTS
        hist = [hist[int(i * step)] for i in range(_MAX_POINTS)]
    with _lock:
        totals = dict(_totals)
    return {
        "current": hist[-1] if hist else None,
        "history": hist,
        "totals": totals,
        "uptime_s": round(time.time() - _start_time),
        "interval_s": _INTERVAL,
    }


# ---------------------------------------------------------------- static info


def _kv_mode():
    """Effective K/V/SWA precision display (env wins; tabby maps config->env)."""
    m = config.model

    def resolve(override_env, cfg_side, cfg_both, legacy_int8):
        v = os.environ.get(override_env) or cfg_side
        if v:
            return str(v).lower()
        v = os.environ.get("EXL2_KV") or cfg_both
        if v:
            return str(v).lower()
        return "int8" if legacy_int8 else "fp16"

    k = resolve("EXL2_KV_K", m.kv_cache_k, m.kv_cache, m.kv_cache_int8)
    v = resolve("EXL2_KV_V", m.kv_cache_v, m.kv_cache, m.kv_cache_int8)
    swa = os.environ.get("EXL2_KV_SWA") or m.swa_kv_cache or "fp16"
    return {"k": k, "v": v, "swa": str(swa).lower()}


def effective_ban_regex() -> List[str]:
    """The patterns actually applied to requests by default: a sampler override
    preset's ban_regex wins, else config.yml sampling.ban_regex."""
    from common.sampling import get_default_sampler_value

    p = get_default_sampler_value("ban_regex", None)
    if p is None:
        p = config.sampling.ban_regex or []
    if isinstance(p, str):
        p = [p]
    return [str(x) for x in p if x]


def describe_regex_rules() -> List[str]:
    """Short human-readable summaries of the active ban_regex patterns (never
    the raw patterns). Owner-provided web.regex_descriptions win when present."""
    patterns = effective_ban_regex()
    overrides = list(config.web.regex_descriptions or [])
    out = []
    for i, p in enumerate(patterns):
        if i < len(overrides) and overrides[i]:
            out.append(str(overrides[i])[:200])
            continue
        out.append(_describe_one_regex(str(p)))
    # Dedupe identical summaries, keeping order, with a count suffix.
    counts = collections.Counter(out)
    seen = set()
    deduped = []
    for text in out:
        if text in seen:
            continue
        seen.add(text)
        n = counts[text]
        deduped.append(f"{text} ({n} rules)" if n > 1 else text)
    return deduped


def _describe_one_regex(p: str) -> str:
    s = p.lower()
    # Phrase view: regex sources put \s+ between words; flatten for matching.
    flat = re.sub(r"\\s\+", " ", s)
    if "more than just" in flat:
        return 'Blocks "more than just a …" phrasing'
    if "less about" in flat and "more" in flat:
        return 'Blocks "less about X, more about Y" phrasing'
    if "not" in flat and "but also" in flat:
        return 'Blocks "not only X, but also Y" phrasing'
    if "not" in flat and "but" in flat:
        return 'Blocks "not X, but Y" contrastive phrasing'
    if "is\\s+not" in p and "about" in s:
        return 'Blocks "X is not about Y, it\'s about Z" phrasing'
    if "it'?s" in p and "not" in s:
        return 'Blocks "it\'s not X, it\'s Y" phrasing'
    if "n['\u2019]t" in p:
        return 'Blocks negation-pivot sentences ("isn\'t …; it …")'
    if "eyes" in s and "gaze" in s and "said" in s:
        return 'Blocks body-language comma splices (", eyes …" without a dialogue tag)'
    return "Blocks a banned phrase pattern"


def _aux_models():
    """Loaded rerank/embeddings/vision-tower info for users WITH per-key access."""
    from common import model

    def info(container, endpoints, limits):
        loaded = bool(container is not None and getattr(container, "loaded", False))
        name = None
        if container is not None:
            md = getattr(container, "model_dir", None)
            name = md.name if md is not None else None
        return {"loaded": loaded, "model": name, "endpoints": endpoints, "limits": limits}

    em, rr, vi = config.embeddings, config.rerank, config.vision
    tts, comfy = config.proxy.tts, config.proxy.comfyui
    return {
        "embeddings": info(
            model.embeddings_container, ["/v1/embeddings"],
            {
                "max_concurrent": em.embeddings_max_concurrent,
                "max_concurrent_per_key": em.embeddings_max_concurrent_per_key,
            },
        ),
        "rerank": info(
            model.rerank_container, ["/v1/rerank", "/rerank"],
            {
                "max_concurrent": rr.rerank_max_concurrent,
                "max_concurrent_per_key": rr.rerank_max_concurrent_per_key,
            },
        ),
        "vision": info(
            model.vision_container, ["/v1/chat/completions (image input)"],
            {
                "max_images_per_prompt": vi.vision_max_images_per_prompt,
                "max_soft_tokens": vi.vision_max_soft_tokens,
                "max_concurrent": vi.vision_max_concurrent,
                "max_concurrent_per_key": vi.vision_max_concurrent_per_key,
                "rate_limit_per_key": vi.vision_rate_limit_per_key,
                "rate_window_s": vi.vision_rate_window,
            },
        ),
        # Service proxies (config-gated, no local container). The internal
        # upstream URLs are NEVER included here — public page info only.
        "tts": {
            "loaded": bool(tts.enable),
            "model": "faster-qwen3-tts" if tts.enable else None,
            "endpoints": ["/v1/audio/speech", "/v1/audio/voices"],
            "limits": {"max_input_chars": tts.max_input_chars},
            "default_voice": tts.default_voice,
            "default_model": tts.default_model,
            "voices": list(tts.voices or []),
        },
        "comfyui": {
            "loaded": bool(comfy.enable),
            "model": "ComfyUI" if comfy.enable else None,
            "endpoints": [
                "/v1/comfyui/prompt", "/v1/comfyui/history", "/v1/comfyui/view",
                "/v1/comfyui/queue", "/v1/comfyui/upload/image", "/v1/comfyui/ws",
            ],
            "limits": {},
        },
    }


_SAMPLER_GROUPS = [
    {"name": "Temperature", "params": "temperature, temperature_last, min_temp, max_temp, temp_exponent, smoothing_factor"},
    {"name": "Top-K / Top-P / Top-A / Min-P", "params": "top_k, top_p, top_a, min_p"},
    {"name": "Typical / TFS / Skew", "params": "typical, tfs, skew"},
    {"name": "XTC", "params": "xtc_probability, xtc_threshold"},
    {"name": "Repetition / frequency / presence penalties", "params": "repetition_penalty, penalty_range, repetition_decay, frequency_penalty, presence_penalty"},
    {"name": "DRY", "params": "dry_multiplier, dry_base, dry_allowed_length, dry_range, dry_sequence_breakers"},
    {"name": "Mirostat", "params": "mirostat_mode, mirostat_tau, mirostat_eta"},
    {"name": "Adaptive sampling", "params": "adaptive_target, adaptive_decay"},
    {"name": "Logit bias / token bans", "params": "logit_bias, banned_tokens, allowed_tokens, ban_eos_token, add_bos_token"},
    {"name": "Stop / banned strings / regex bans", "params": "stop, banned_strings, ban_regex"},
    {"name": "Token healing", "params": "token_healing"},
    {"name": "Loop detection", "params": "loop_detect_window"},
    {"name": "N-gram speculation", "params": "speculative_ngram"},
]


def _api_features():
    """Supported endpoints, samplers and request-level options for the page."""
    from common import sampling as sampling_mod

    servers = [s.lower() for s in (config.network.api_servers or ["oai"])]
    oai = "oai" in servers
    v2_meta = (os.environ.get("EXL2_PROMPT_V2_META_PATH")
               or config.model.prompt_cache_v2_metadata_path)
    v2_data = (os.environ.get("EXL2_PROMPT_V2_DATA_PATH")
               or config.model.prompt_cache_v2_data_path)
    v2 = bool(v2_meta and v2_data
              and os.environ.get("EXL2_PROMPT_V2", "1") != "0")
    return {
        "chat_completions": oai,
        "text_completions": oai and not bool(config.network.disable_text_completion),
        "kobold": "kobold" in servers,
        "tts": bool(config.proxy.tts.enable),
        "comfyui": bool(config.proxy.comfyui.enable),
        "mcp": bool(config.mcp.enable),
        "samplers": _SAMPLER_GROUPS,
        "sampler_override_preset": sampling_mod.overrides_container.selected_preset,
        "structured_output": ["json_schema", "regex_pattern", "grammar_string (KBNF)"],
        "tool_format": config.model.tool_format or None,
        "logprobs": "single-job path only (concurrent batch streams return tokens only)",
        "cache_salt": {
            "auto_per_key": True,
            "explicit_override": True,
            "note": (
                "Prompt-cache namespaces are isolated per API key automatically "
                "(the key is SHA-256 hashed; the raw key is never stored). Send an "
                "explicit cache_salt to share one cache namespace across keys."
            ),
        },
        "per_request_overrides": [
            "ban_regex", "reasoning_budget_tokens", "reasoning_budget_message", "cache_salt",
        ],
        "full_behavior": "HTTP 429 + Retry-After when all slots are busy",
        "prompt_cache": (
            "Chat continuations reuse cached K/V (append-only per slot). Idle "
            "lineages persist to a split disk store: fast lookup metadata on "
            "SSD/NVMe, K/V payloads on a high-bandwidth HDD array (no RAM "
            "cache). Survives restarts and reboots; matching conversations "
            "restore without re-prefill."
            if v2 else
            "Chat continuations reuse cached K/V (append-only per slot); idle "
            "lineages can offload to RAM/disk cold tiers and restore without re-prefill"
        ),
        "prompt_cache_v2": v2,
    }


def static_info():
    """Public page info: customization + model card + policies + aux models.
    No secrets, no key-holder identities, no paths."""
    from common import model

    w = config.web
    c = model.container
    loaded = bool(c is not None and getattr(c, "loaded", False))
    card = None
    if loaded:
        try:
            card = c.model_info()
        except Exception:
            card = None

    model_out = {"loaded": loaded, "name": None, "max_seq_len": None, "slots": None,
                 "cache_mode": None, "tp_backend": None, "draft": None, "family": None}
    if loaded:
        # Model family for the chat UI's per-family behaviour (e.g. Gemma-4's
        # thought channel vs Muse's channel parser). Flag-based, no config.
        if getattr(c, "is_gemma4", False):
            model_out["family"] = "gemma4"
        elif getattr(c, "is_muse", False):
            model_out["family"] = "muse_glimmer"
        elif getattr(c, "is_animus", False):
            model_out["family"] = "animus"
    if card is not None:
        p = card.parameters
        model_out.update(
            name=card.id,
            max_seq_len=p.max_seq_len,
            slots=p.max_batch_size,
            cache_mode=p.cache_mode,
            tp_backend=p.tensor_parallel_backend,
        )
        if p.draft is not None:
            model_out["draft"] = {
                "name": p.draft.id,
                "mode": (p.draft.parameters.draft_mode if p.draft.parameters else None),
            }

    # Effective scheduler/policy state from the live generator when available.
    gen = getattr(c, "generator", None) if loaded else None
    pq = bool(getattr(gen, "priority_queue", False)) if gen is not None else bool(
        config.model.priority_queue
    )
    preempt = bool(getattr(gen, "priority_preempt", False)) if gen is not None else bool(
        config.model.prompt_preempt
        if config.model.prompt_preempt is not None
        else config.model.priority_preempt
    )
    reprocess = int(getattr(gen, "max_reprocess_tokens", 0) or 0) if gen is not None else int(
        os.environ.get("EXL2_MAX_REPROCESS_TOKENS", config.model.max_reprocess_tokens or 0)
    )
    rb = int(getattr(c, "reasoning_budget_tokens", 0) or 0) if loaded else int(
        config.model.reasoning_budget_tokens or 0
    )

    return {
        "page": {
            "title": w.title or "TabbyAPI",
            "tagline": w.tagline or "",
            "announcement": w.announcement or "",
            "discord_url": w.discord_url or "",
            "accent_color": w.accent_color or "#e8a33d",
            "background_video": w.background_video or "",
            "background_poster": w.background_poster or "",
            "logo": w.logo or "",
            "footer": w.footer or "",
            "show_stats": bool(w.show_stats),
            "registration_enabled": bool(w.registration_enable),
            "pow_bits": int(w.pow_bits or 18),
            "min_fill_ms": int(w.min_fill_ms or 0),
            "unused_key_days": int(w.unused_key_days or 0),
        },
        "model": model_out,
        "kv_cache": _kv_mode(),
        "policies": {
            "priority_queue": pq,
            "prompt_preempt": preempt,
            "max_reprocess_tokens": reprocess,
            "reasoning_budget_tokens": rb,
            "regex_rules": describe_regex_rules(),
            "regex_rule_count": len(effective_ban_regex()),
            "key_limits_defaults": {
                f: int(getattr(config.limits, "default_" + f, 0) or 0)
                for f in (
                    "max_tokens", "max_prompt_tokens", "token_budget_per_min",
                    "token_budget_per_hour", "rate_per_sec", "rate_per_min", "rate_per_hour",
                )
                if int(getattr(config.limits, "default_" + f, 0) or 0) > 0
            },
        },
        "aux_models": _aux_models(),
        "api": _api_features(),
        "auth_enabled": not _auth_disabled(),
    }


def _auth_disabled():
    import common.auth as auth

    return bool(auth.DISABLE_AUTH)
