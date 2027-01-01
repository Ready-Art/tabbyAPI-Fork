"""
Async generation wrapper for the ReadyArt exllamav2 fork's TP/MTP paths.

The fork's dynamic (paged) generator has no sliding-window support in its
tensor-parallel attention kernel, and the multiprocess backend (TPProcessGroup)
is not a drop-in ExLlamaV2 model. Those paths are driven instead by:

  * SP: the fork's ExLlamaV2StreamingGenerator on a load_tp/load_tp_gen model,
    optionally with a Gemma4AssistantDrafter (mtp_drafter=...).
  * MP: a TPProcessGroup (one worker process per GPU). Plain decoding reuses the
    streaming generator through a model/cache adapter; greedy MTP uses the
    fork's MTPMPDriver (graphed verify window).

This module exposes the same job/result interface the container consumes from
ExLlamaV2DynamicGeneratorAsync / ExLlamaV2DynamicJobAsync: jobs are async
iterables yielding dicts with stage="streaming", and the final dict carries
eos + metrics (prompt_tokens, cached_tokens, time_prefill, ...).

With max_batch == 1 (the default) one job runs at a time: these paths own a single
cache. With max_batch > 1 (MP + MTP only, opt-in via the container's max_batch_size)
a slot scheduler runs up to max_batch concurrent jobs: one cache row per job,
serialized chunked prefills interleaved with shared batched graphed MTP verify
rounds, and a per-slot append-only prompt cache (reuse only on strict prefix
extension of the slot's own lineage -- slots never share K/V).
"""

from __future__ import annotations

import asyncio
import math
import os
import threading
import time
from typing import List, Optional

import numpy as np
import torch

from common.errors import FullReprocessExceededError
from common.logger import xlogger
from exllamav2 import ExLlamaV2Tokenizer
from exllamav2.ext import exllamav2_ext as ext_c
from exllamav2.generator import ExLlamaV2Sampler, ExLlamaV2StreamingGenerator
from exllamav2.generator.filters import ExLlamaV2Filter


def _is_greedy(settings: ExLlamaV2Sampler.Settings) -> bool:
    """
    True when sampling reduces to argmax of the raw logits, i.e. when the
    greedy-only MP MTP driver produces exactly what the sampler would pick.

    Mirrors the fork's C++ sampler: top_k == 1 leaves a single candidate, so
    top_p/top_a/min_p/tfs/typical/mirostat/temperature are all no-ops (each is
    guarded by num_candidates > 1, and softmax/temperature are monotonic).
    Only logit modifiers applied before top_k (penalties, bias, DRY, XTC,
    filters, CFG) or post-sampling hooks can change the result.
    """

    return (
        settings.top_k == 1
        and settings.token_bias is None
        and settings.token_repetition_penalty == 1.0
        and settings.token_frequency_penalty == 0.0
        and settings.token_presence_penalty == 0.0
        and settings.dry_multiplier == 0.0
        and settings.xtc_probability == 0.0
        and settings.cfg_scale is None
        and not settings.post_sampling_hooks
    )


def _strings_to_utf32(strings: List[str]):
    """UTF-32 buffer + offsets for ext_c.partial_strings_match (see streaming.py)."""

    if not strings:
        return bytearray(), None

    encoded = [s.encode("utf-32-le") for s in strings]
    lengths = [len(s) for s in encoded]
    offsets = [0] + lengths
    for i in range(1, len(offsets)):
        offsets[i] += offsets[i - 1]
    buf = bytearray(offsets[-1])
    for s, off in zip(encoded, offsets[:-1]):
        buf[off : off + len(s)] = s
    return (
        np.frombuffer(buf, dtype=np.uint8),
        np.frombuffer(np.array(offsets, dtype=np.int32), dtype=np.uint8),
    )


class _ThoughtPhaseGate:
    """Locate the answer phase in a decoded generation, so stop strings bound the
    ANSWER and never the model's private reasoning.

    /chat unconditionally adds a roleplay stop string ("\\n<Persona>:") so the
    model does not write the user's persona lines. Matched against the raw stream
    it also fires INSIDE the thought channel -- the model plans a persona line
    there ("Harlan: asks about the word") -- which ends generation with the
    thought visible and no reply at all. Same principle as the structured-output
    thought gate: constraints apply to the answer, not to reasoning.
    """

    def __init__(self, settings):
        self.start_tag = getattr(settings, "reasoning_start_tag", None) or ""
        self.end_tag = getattr(settings, "reasoning_end_tag", None) or ""
        self.channel_tag = getattr(settings, "reasoning_channel_tag", None) or ""
        self.self_channel = getattr(settings, "reasoning_self_channel", None) or ""
        self.start_open = bool(getattr(settings, "reasoning_budget_start_open", False))
        self.enabled = bool(self.end_tag)
        self._self_rec = (
            self.self_channel[len(self.channel_tag):]
            if self.self_channel and self.channel_tag else None
        )

    def _thought_end(self, full, pos):
        """Offset just past the thought closer, or -1 while still thinking."""
        e = full.find(self.end_tag, pos)
        best = e + len(self.end_tag) if e >= 0 else -1
        if self.channel_tag:
            # Muse closes by transitioning to a NON-self recipient header too
            # (" to=user<|message|>"), not only via <|eom|>.
            search = pos
            while True:
                h = full.find(self.channel_tag, search)
                if h < 0:
                    break
                rec_start = h + len(self.channel_tag)
                j = rec_start
                while j < len(full) and (full[j].isalnum() or full[j] == "_"):
                    j += 1
                rec = full[rec_start:j]
                if rec and rec != self._self_rec:
                    if best < 0 or j < best:
                        best = j
                    break
                search = h + len(self.channel_tag)
        return best

    def answer_start(self, full):
        """Absolute offset where the answer phase begins, or None when the tail
        is still inside the thought channel (stop strings must not fire yet)."""
        if not self.enabled:
            return 0
        pos = 0
        if not self.start_open:
            o = full.find(self.start_tag) if self.start_tag else -1
            if o < 0:
                return 0          # never opened thought -> whole stream is answer
            pos = o + len(self.start_tag)
        while True:
            end = self._thought_end(full, pos)
            if end < 0:
                return None       # still thinking
            pos = end
            o = full.find(self.start_tag, pos) if self.start_tag else -1
            if o < 0:
                return pos
            pos = o + len(self.start_tag)


class _StopStringMatcher:
    """
    Incremental stop-string matching with partial-match hold, mirroring the
    streaming generator's behavior for the MP MTP driver path.

    thought: optional _ThoughtPhaseGate. When given, `full` (the whole decoded
    generation) must be passed to feed() so matching can be confined to the
    answer phase; thought-phase text is emitted unguarded.
    """

    def __init__(self, stop_strings: List[str], thought: "_ThoughtPhaseGate | None" = None):
        self.stop_strings = stop_strings
        self.buf, self.offsets = _strings_to_utf32(stop_strings)
        self.thought = thought

    def feed(self, text: str, full: str = None):
        """
        Returns (emit_text, matched_string_or_None, hold: bool).
        hold=True means the text ends in a partial stop-string match and must
        be retained until more output resolves it.
        """

        if self.offsets is None or not text:
            return text, None, False

        head = ""
        if self.thought is not None and self.thought.enabled and full is not None:
            ans = self.thought.answer_start(full)
            if ans is None:
                return text, None, False      # inside thought: never stop
            skip = ans - (len(full) - len(text))
            if skip > 0:
                head, text = text[:skip], text[skip:]
                if not text:
                    return head, None, False

        # partial_strings_match returns the TEXT POSITION of a full match
        # (or -2 for a partial match at the tail), not a string index.
        match = ext_c.partial_strings_match(
            np.frombuffer(text.encode("utf-32-le"), dtype=np.uint8),
            self.offsets,
            self.buf,
        )
        if match >= 0:
            matched = next(
                (s for s in self.stop_strings if text[match:].startswith(s)), None
            )
            return head + text[:match], matched, False
        if match == -2:
            return head, None, True
        return head + text, None, False


class _MPModelAdapter:
    """
    Presents a TPProcessGroup as the model object expected by the streaming
    generator: every forward becomes a distributed collective. The group's
    master rank cache advances in lockstep with the workers, so cache
    bookkeeping stays consistent through _MPCacheProxy.
    """

    def __init__(self, tp_group):
        self.pg = tp_group
        self.config = tp_group.config

    def forward(
        self,
        input_ids: torch.Tensor,
        cache,
        preprocess_only: bool = False,
        last_id_only: bool = False,
        loras=None,
        input_mask=None,
        position_offsets=None,
        abort_event=None,
        indexed_embeddings=None,
        **kwargs,
    ):
        # LoRA on MP is identity-driven (theplan.md §13): the row's lora_id (set by
        # the scheduler) gates the per-row masks on every rank; the loras argument
        # itself is not applied here.
        if input_mask is not None or position_offsets is not None:
            raise ValueError("input_mask/position_offsets are not supported with the MP backend")
        if indexed_embeddings is not None:
            raise ValueError("Multimodal embeddings are not supported with the MP backend")
        if kwargs.get("return_last_state"):
            raise ValueError("return_last_state is not supported through the MP adapter")

        q_len = input_ids.shape[-1]
        if q_len == 0:
            return None

        # preprocess_only discards logits, so only the last row is needed -- computing
        # full-vocab logits for every chunk and concatenating them OOMs on long prompts
        # (the non-MTP streaming prefill path; stuff91.txt: 1.5 GiB torch.cat).
        logits = self.pg.forward(
            input_ids.cpu(),
            self.pg.cache.current_seq_len,
            q_len,
            1,
            last_id_only or preprocess_only,
        )
        return None if preprocess_only else logits


class _MPCacheProxy:
    """
    Cache facade for the streaming generator in MP mode. Reads delegate to the
    master rank cache; writes to current_seq_len fan out to every worker so
    rewinds (token healing, banned strings) stay distributed-consistent. Other
    attribute writes (e.g. window_beg) go to the master rank cache.
    """

    def __init__(self, tp_group):
        object.__setattr__(self, "_pg", tp_group)

    @property
    def current_seq_len(self):
        return self._pg.cache.current_seq_len

    def __setattr__(self, name, value):
        if name == "current_seq_len":
            self._pg.mtp_set_seq_len(int(value))
        else:
            setattr(self._pg.cache, name, value)

    def __getattr__(self, name):
        return getattr(self._pg.cache, name)


class _MPModelAdapterRow(_MPModelAdapter):
    """
    Row-scoped MP adapter for plain (non-MTP) solo runs in multi-batch mode: every
    forward targets ONE cache row. Prefill chunks go through the eager row path;
    single-token decode uses the batched graph machinery at B=1 (row_map=[r]) and
    advances the row's position explicitly (forward_batch, like the MTP driver,
    leaves bookkeeping to its caller).
    """

    def __init__(self, tp_group, row):
        super().__init__(tp_group)
        self.row = row

    def forward(
        self,
        input_ids: torch.Tensor,
        cache,
        preprocess_only: bool = False,
        last_id_only: bool = False,
        loras=None,
        input_mask=None,
        position_offsets=None,
        abort_event=None,
        indexed_embeddings=None,
        **kwargs,
    ):
        # LoRA on MP is identity-driven (theplan.md §13); see _MPModelAdapter.forward.
        if input_mask is not None or position_offsets is not None:
            raise ValueError("input_mask/position_offsets are not supported with the MP backend")
        if indexed_embeddings is not None:
            raise ValueError("Multimodal embeddings are not supported with the MP backend")
        if kwargs.get("return_last_state"):
            raise ValueError("return_last_state is not supported through the MP adapter")

        q_len = input_ids.shape[-1]
        if q_len == 0:
            return None
        r = self.row
        if q_len == 1 and not preprocess_only:
            logits = self.pg.forward_batch(
                input_ids.cpu(), [self.pg.cache.seq_lens[r]], [r],
                last_id_only=last_id_only,
            )
            self.pg.mtp_set_seq_len_row(r, self.pg.cache.seq_lens[r] + 1)
            return logits
        return self.pg.forward_row(
            r, input_ids.cpu(), last_id_only or preprocess_only, preprocess_only
        )


class _MPCacheProxyRow:
    """
    Row-scoped cache facade for the streaming generator: current_seq_len reads/writes
    map to seq_lens[row] (writes fan out to every worker), window_beg to
    window_begs[row]; everything else delegates to the persistent row view.
    """

    def __init__(self, tp_group, row):
        object.__setattr__(self, "_pg", tp_group)
        object.__setattr__(self, "_row", row)

    @property
    def current_seq_len(self):
        return self._pg.cache.seq_lens[self._row]

    def __setattr__(self, name, value):
        if name == "current_seq_len":
            self._pg.mtp_set_seq_len_row(self._row, int(value))
        elif name == "window_beg":
            self._pg.cache.window_begs[self._row] = int(value)
        else:
            setattr(self._pg.cache.row_view(self._row), name, value)

    def __getattr__(self, name):
        return getattr(self._pg.cache.row_view(self._row), name)


def _pending_discard(pending, job):
    """Remove *job* from *pending* by identity; return True if it was present.

    ``list.remove`` uses ``__eq__`` and raises ``ValueError: list.remove(x): x not
    in list`` when the job is absent. The batch scheduler builds its ``eligible``
    list once, then the batched-prefill attempt may already have consumed (and
    removed) ``eligible[0]`` -- e.g. a DFlash/serial admission that appends no
    batched plan, or an admission that raised -- before the serial fallthrough
    tried to remove it again, aborting the whole chat completion. Identity
    removal is the same O(len(pending)) scan (pending is bounded by max_batch
    plus queued arrivals) but never raises and never removes a different job
    that merely compares equal. Callers treat a False result as "already
    consumed; rebuild the candidate list" rather than re-admitting the job.
    """
    for i, j in enumerate(pending):
        if j is job:
            del pending[i]
            return True
    return False


def _prefix_match_len(ids_cpu, cached, m):
    """Length of the shared token prefix of two (1, n) id tensors, capped at m."""
    if m <= 0:
        return 0
    if torch.equal(ids_cpu[:, :m], cached[:, :m]):
        return m
    diff = (ids_cpu[0, :m] != cached[0, :m]).nonzero()
    return int(diff[0]) if diff.numel() else m


_CENSUS_PREV = {}


def _tensor_census(dev, top = 14):
    """EXL2_VRAM_CENSUS: live CUDA tensors on one device grouped by (dtype, storage
    bytes), deduped by storage so views are not double-counted. A leak shows up as a
    growing COUNT of same-sized storages across job boundaries; a grow-only buffer
    shows up as growing storage bytes. Returns (total_bytes, [(dtype, nbytes, count,
    rep_shape), ...]) sorted by aggregate size."""
    import gc
    from collections import defaultdict
    stor = {}
    for o in gc.get_objects():
        if not torch.is_tensor(o) or not o.is_cuda or o.device.index != dev:
            continue
        try:
            s = o.untyped_storage()
            p = s.data_ptr()
        except Exception:
            continue
        if p and p not in stor:
            stor[p] = (str(o.dtype), s.nbytes(), tuple(o.shape))
    agg = defaultdict(lambda: [0, 0, None])
    for dt, nb, shp in stor.values():
        a = agg[(dt, nb)]
        a[0] += 1
        a[1] += nb
        a[2] = shp
    rows = sorted(agg.items(), key = lambda kv: -kv[1][1])[:top]
    total = sum(v[1] for v in agg.values())
    flat = {k: (v[0], v[1], v[2]) for k, v in agg.items()}
    return total, [(dt, nb, cnt, shp) for (dt, nb), (cnt, _tot, shp) in rows], flat


def _worker_tensor_census(ctx):
    """Per-rank tensor census for EXL2_VRAM_CENSUS (runs via the 'exec' command)."""
    return _tensor_census(torch.cuda.current_device())


def _ref_chain(t, depth = 7):
    """EXL2_VRAM_REFS: walk gc referrers from a live tensor to its owner, printing
    dict keys / container sizes / module identity so a retained buffer can be
    attributed to the exact cache that holds it."""
    import gc
    import types
    skip = (types.FrameType, types.FunctionType, types.GeneratorType,
            type(iter([])), type(iter(())))
    out = []
    cur = t
    seen = {id(t)}
    for _ in range(depth):
        refs = []
        for r in gc.get_referrers(cur):
            if id(r) in seen or isinstance(r, skip):
                continue
            # gc.get_objects() itself references every tracked object -- exclude it
            # (and any other census-sized list) or the chain dead-ends in the probe.
            if isinstance(r, (list, tuple)) and len(r) > 20000:
                continue
            refs.append(r)
        if not refs:
            break
        refs.sort(key = lambda r: 0 if isinstance(r, dict)
                  else 2 if isinstance(r, (list, tuple, set)) else 1)
        r = refs[0]
        seen.add(id(r))
        if isinstance(r, dict):
            ks = [k for k, v in r.items() if v is cur]
            out.append(f"dict{ks[:3]}")
        elif isinstance(r, (list, tuple, set)):
            out.append(f"{type(r).__name__}[{len(r)}]")
        else:
            extra = ""
            for a in ("layer_idx", "key", "out_features", "in_features"):
                if hasattr(r, a):
                    extra += f" {a}={getattr(r, a)}"
            out.append(type(r).__name__ + extra)
        cur = r
    return " <- ".join(out)


def _census_refs(dev, shapes):
    """One referrer chain per requested shape (first live tensor found)."""
    import gc
    want = {tuple(s) for s in shapes}
    found = {}
    for o in gc.get_objects():
        if torch.is_tensor(o) and o.is_cuda and o.device.index == dev:
            s = tuple(o.shape)
            if s in want and s not in found:
                found[s] = _ref_chain(o)
                if len(found) == len(want):
                    break
    return found


def _worker_vram_stats(ctx):
    """Per-rank allocator stats for EXL2_VRAM_WATCH (runs via the 'exec' command)."""
    d = torch.cuda.current_device()
    m = ctx.get("model")
    tg = getattr(m, "tp_graph", None)
    c = getattr(m, "tp_context", None)
    return (
        torch.cuda.memory_allocated(d) / 2**20,
        torch.cuda.memory_reserved(d) / 2**20,
        len(tg.runners) if tg is not None else -1,
        (len(c.fi_decode), len(c.fi_prefill), len(c.fi_decode_rows))
        if c is not None else (-1, -1, -1),
    )


def _cache_slot_kv_bytes(cache):
    """Preallocated KV bytes ONE cache row (slot) holds on this rank.

    The KV for every slot is reserved at load (cache_size spans all max_batch
    rows), so admitting a job into a free row allocates no new KV. Sum the fp16
    K/V rings + full layers and the INT8-primary K/V + fp16 scales, then divide
    by the batch (row) count. Used by the admission gate to credit free slots'
    already-resident KV back to the free-VRAM figure."""
    batch = max(1, getattr(cache, "batch_size", 1))
    total = 0
    ks = getattr(cache, "key_states", [])
    vs = getattr(cache, "value_states", [])
    for l in range(len(ks)):
        kc = ks[l]
        vc = vs[l] if l < len(vs) else None
        if kc is not None:
            total += kc.numel() * kc.element_size()
        if vc is not None:
            total += vc.numel() * vc.element_size()
    for (ki, vi, ksc, vsc) in getattr(cache, "kv_i8", {}).values():
        total += ki.numel() * ki.element_size()
        total += vi.numel() * vi.element_size()
        total += ksc.numel() * ksc.element_size()
        total += vsc.numel() * vsc.element_size()
    for lst in (getattr(cache, "gdn_conv_states", []) or [],
                getattr(cache, "gdn_ssm_states", []) or []):
        for t in lst:
            if t is not None:
                total += t.numel() * t.element_size()
    return total // batch


def _worker_slot_kv_bytes(ctx):
    """Per-rank per-slot KV bytes for the admission gate (via the 'exec' command)."""
    return _cache_slot_kv_bytes(ctx["cache"])


def _mem_available_bytes():
    """MemAvailable from /proc/meminfo (Linux); None where unavailable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def _cache_fingerprint(pg, drafter):
    """Identity of everything that changes the MEANING of stored K/V bytes.
    A persistent disk lineage is restored only when this matches: model change
    (model_key) or any invalidating setting change (precision, geometry, rope,
    ring/chunk size, TP layout, drafter) drops it. Conservative: anything unsure
    is included; a false mismatch only costs a re-prefill, never corruption."""
    import hashlib
    import json as _json
    cfg = getattr(getattr(pg, "model", None), "config", None)
    dcfg = getattr(drafter, "config", None)
    # Head-group KV sharding (EXL2_TP_KV_GROUP) changes the PER-RANK K/V head count
    # without touching cfg.num_key_value_heads, so the packed stripe width changes
    # while every cfg-derived field above stays identical. Key on the mode and on the
    # cache's actual narrowed head count, or a layout toggle restores wide stripes
    # into a narrow cache.
    _c = getattr(pg, "cache", None)
    _lkv = getattr(_c, "layer_num_kv_heads", None)
    if _lkv is None:
        _lkv = getattr(getattr(_c, "_cache", None), "layer_num_kv_heads", None)
    d = {
        "layers": getattr(cfg, "num_hidden_layers", 0),
        "heads": getattr(cfg, "num_attention_heads", 0),
        "kvh": getattr(cfg, "num_key_value_heads", 0),
        "hd": getattr(cfg, "head_dim", 0),
        "hidden": getattr(cfg, "hidden_size", 0),
        "swa": getattr(cfg, "sliding_window", 0) or 0,
        "theta": getattr(cfg, "rope_theta", 0),
        "rope_scale": getattr(cfg, "rope_scale", 1.0),
        "rope_alpha": getattr(cfg, "rope_alpha", 1.0),
        "max_pos": getattr(cfg, "max_position_embeddings", 0),
        "kv_k": os.environ.get("EXL2_KV_K", ""),
        "kv_v": os.environ.get("EXL2_KV_V", ""),
        "kv_swa": os.environ.get("EXL2_KV_SWA", ""),
        "kv_legacy": os.environ.get("EXL2_KV", ""),
        "kv_i8_group": os.environ.get("EXL2_KV_INT8_GROUP", ""),
        "kv_q6_group": os.environ.get("EXL2_KV_Q6_GROUP", ""),
        "mtp_weights": os.environ.get("EXL2_MTP_WEIGHTS", ""),
        "mtp_kv": os.environ.get("EXL2_MTP_KV", ""),
        "eagle_kv_group": os.environ.get("EXL2_EAGLE_KV_GROUP", ""),
        "chunk": getattr(pg, "max_input_len", 0),
        "row_depth": getattr(getattr(pg, "cache", None), "max_seq_len", 0),
        "max_batch": getattr(pg, "max_batch", 1),
        # Unified paged pool: mode + geometry change the K/V layout, so a toggle
        # or resize wipes restored lineages (one-time cold wipe, never corruption).
        "kv_pool": os.environ.get("EXL2_KV_POOL", ""),
        "kv_group": os.environ.get("EXL2_TP_KV_GROUP", "1"),
        "cache_kvh": int(_lkv[0]) if _lkv else 0,
        "pool_tokens": getattr(getattr(pg, "cache", None), "pool_tokens", 0),
        "pool_page": getattr(getattr(pg, "cache", None), "page_size", 0),
        "world": len(getattr(pg, "workers", {}) or {}) + 1,
        "split": list(getattr(pg, "gpu_split", []) or []),
        "drafter_type": type(drafter).__name__ if drafter is not None else "",
        "drafter_builtin": bool(getattr(drafter, "is_builtin", False)),
        "drafter_name": str(getattr(dcfg, "name", "") or ""),
        "drafter_layers": getattr(dcfg, "num_hidden_layers", 0),
    }
    return hashlib.sha256(_json.dumps(d, sort_keys=True).encode()).hexdigest()[:32]


def _estimate_offload_bytes(pg, row, pos, wb):
    """Host bytes an offload of (row, pos, wb) will hold across ALL ranks: the
    KV pack (same walk as _pack_row_offload) plus the detached prompt-boundary
    ring snapshot, estimated from the master's cache geometry (per-rank shard
    shapes are identical; layers may split unevenly but kv-head shards do not).
    Used to evict cold entries BEFORE the offload allocates."""
    cache = pg.cache
    world = len(pg.workers) + 1
    ring = getattr(cache, "kv_state_size", 0)
    n = max(0, min(pos - wb, ring))
    kv = 0
    snap = 0
    if getattr(cache, "paged", False):
        # Paged pool: estimate from LOGICAL counts (full [0, pos), SWA ring
        # [0, n)), not arena depth -- the row-mode walk below would read
        # key_states arenas as if shape[1] were a row depth and over-estimate
        # by orders of magnitude, making make_room() refuse every offload.
        for l, pair in getattr(cache, "kv_i8", {}).items():
            count = n if cache.is_swa_layer[l] else pos
            if count <= 0:
                continue
            for t in pair:
                if t is not None:
                    b = count * math.prod(t.shape[2:]) * t.element_size()
                    kv += b
                    if cache.is_swa_layer[l]:
                        snap += b   # ring snapshot duplicates the SWA pack
        total = (kv + snap) * world
        d = getattr(pg, "mtp_drafter", None)
        if d is not None and getattr(d, "is_builtin", False):
            dd = getattr(d, "d", None)
            if dd is not None and getattr(dd, "k_cache", None) is not None:
                ntok = dd.kv_lens[row] if row < len(dd.kv_lens) else 0
                per = dd.nkv * dd.hd
                total += 4 * ntok * per
                if getattr(dd, "_int8_kv", False):
                    total += 2 * ntok * per + 4 * ntok * dd.nkv
        return total
    i8 = getattr(cache, "kv_i8", {})
    for l in range(len(cache.key_states)):
        if l in i8:
            ki = i8[l][0]
            kh, hd = ki.shape[2], ki.shape[3]
            kv += 2 * pos * kh * hd + 4 * pos * kh
            continue
        kc = cache.key_states[l]
        if kc is None:
            continue
        kh, hd = kc.shape[2], kc.shape[3]
        if kc.shape[1] == ring:
            kv += 4 * n * kh * hd
            snap += 4 * ring * kh * hd
        else:
            kv += 4 * pos * kh * hd
    # Hybrid GDN recurrent state (conv fp16 + SSM fp32), one row per layer --
    # both the live frontier pack and the prompt-boundary snapshot travel.
    for t in getattr(cache, "gdn_conv_states", []) or []:
        if t is not None:
            kv += 2 * t.shape[1] * t.shape[2]
            snap += 2 * t.shape[1] * t.shape[2]
    for t in getattr(cache, "gdn_ssm_states", []) or []:
        if t is not None:
            kv += 4 * t.shape[1] * t.shape[2] * t.shape[3]
            snap += 4 * t.shape[1] * t.shape[2] * t.shape[3]
    total = (kv + snap) * world
    # Built-in MTP drafter's own KV row (master-local): fp16 K/V + the INT8 copy
    # when enabled, over the committed prefix.
    d = getattr(pg, "mtp_drafter", None)
    if d is not None and getattr(d, "is_builtin", False):
        dd = getattr(d, "d", None)
        if dd is not None and getattr(dd, "k_cache", None) is not None:
            ntok = dd.kv_lens[row] if row < len(dd.kv_lens) else 0
            per = dd.nkv * dd.hd
            total += 4 * ntok * per          # fp16 K + V
            if getattr(dd, "_int8_kv", False):
                total += 2 * ntok * per + 4 * ntok * dd.nkv
    return total


class _ColdPromptStore:
    """Cold tiers of the MP+MTP prompt cache (opt-in, EXPERIMENTAL): host RAM
    and/or NVMe/SSD disk, under the VRAM tier (the scheduler's preallocated rows).

    When an idle slot's row is needed by a new job, its lineage is offloaded here
    (per-rank K/V slices stay rank-local; the MTP draft shadow + prompt-boundary
    ring snapshot travel with it) instead of being discarded. A later request
    matching a cold lineage restores it into a free row -- no re-prefill of the
    shared context.

    Tiers (both optional, independently):
      RAM  (prompt_cache_offload + prompt_cache_ram_limit_mb): host tensors,
           millisecond restores.
      DISK (prompt_cache_disk_path + prompt_cache_disk_limit_mb, user-chosen
           directory): one file set per lineage -- each rank writes/reads its
           OWN shard in parallel (the KV never crosses the process pipes), plus
           a tiny master-side index (.meta.json + .ids). Identification/matching
           reads ONLY the in-RAM index (token ids + metadata), never the
           multi-GB payloads. The disk cache PERSISTS across restarts by default
           (persist=True): the index is rebuilt from the previous session's files
           at init and the generator flushes all live lineages to disk at
           shutdown. A lineage is dropped only when its model_key or cache
           fingerprint changes (model change / invalidating setting change).
           persist=False restores the old ephemeral wipe-at-init behavior.

    Eviction behaves identically at both tiers: oldest last_used, then fewest
    hits. RAM-cap pressure tiers the coldest RAM entry to DISK when enabled
    (instead of dropping it); DISK-cap pressure deletes the coldest files.
    Hard byte caps everywhere; an entry larger than a tier's whole cap skips
    that tier. Nothing here allocates VRAM, and every failure degrades to a
    full re-prefill -- never a failed job."""

    def __init__(self, pg, cap_mb, disk_path=None, disk_cap_mb=0, model_key="",
                 persist=True, fingerprint=""):
        self.pg = pg
        self.cap = int(cap_mb) * 2**20
        self.disk_dir = disk_path if (disk_path and int(disk_cap_mb) > 0) else None
        self.disk_cap = int(disk_cap_mb) * 2**20 if self.disk_dir else 0
        self.model_key = model_key
        self.persist = bool(persist)
        self.fingerprint = fingerprint
        self.entries = {}
        self.total = 0        # RAM-tier bytes
        self.disk_total = 0   # DISK-tier bytes
        self.n_offload = 0
        self.n_restore = 0
        self.n_evict = 0
        self.n_dup = 0
        if self.disk_dir:
            try:
                os.makedirs(self.disk_dir, exist_ok=True)
                if self.persist:
                    self._load_disk_index()
                else:
                    self._reset_disk()
            except Exception as e:
                xlogger.warning(
                    f"[prompt-disk] init failed ({type(e).__name__}: {e}); "
                    f"disk tier disabled"
                )
                self.disk_dir = None
                self.disk_cap = 0

    # ------------------------------------------------------------------ disk tier

    def _reset_disk(self):
        """The disk cache is ephemeral: wipe any previous session's files at
        init (server restart / model change / generator recreation). Only
        cache-pattern files are removed -- the user-chosen directory may be
        shared with other data."""
        import glob as _glob
        d = self.disk_dir
        n = 0
        for pat in ("*.m.pt", "*.r*.pt", "*.meta.json", "*.ids", "*.tmp"):
            for p in _glob.glob(os.path.join(d, pat)):
                try:
                    os.remove(p)
                    n += 1
                except Exception:
                    pass
        xlogger.info(
            f"[prompt-disk] reset: removed {n} stale cache files; "
            f"cap {self.disk_cap / 2**20:.0f} MB at {d}"
        )

    def _load_disk_index(self):
        """PERSISTENT disk tier (default): rebuild the in-RAM index from a previous
        session's files instead of wiping them. A lineage is kept only when its
        model_key AND cache fingerprint match the current server (model change or
        an invalidating setting change drops it); shard files must all be present
        with the recorded sizes. Orphans (temps, shards without a valid meta) are
        removed. The disk cap is enforced by evicting the coldest entries."""
        import glob as _glob
        import json as _json
        import numpy as _np
        d = self.disk_dir
        self.entries.clear()
        self.total = 0
        self.disk_total = 0
        kept = dropped = 0
        for mp in sorted(_glob.glob(os.path.join(d, "*.meta.json"))):
            eid = os.path.basename(mp)[: -len(".meta.json")]
            try:
                with open(mp) as f:
                    meta = _json.load(f)
            except Exception:
                self.pg.disk_delete_files(eid, d)
                dropped += 1
                continue
            if (meta.get("model_key") != self.model_key
                    or meta.get("fp", "") != self.fingerprint):
                self.pg.disk_delete_files(eid, d)
                dropped += 1
                continue
            files = meta.get("files") or {}
            idpath = os.path.join(d, f"{eid}.ids")
            ok = bool(files) and os.path.isfile(idpath)
            for name, sz in files.items():
                p = os.path.join(d, name)
                if not os.path.isfile(p) or os.path.getsize(p) != sz:
                    ok = False
                    break
            if not ok:
                self.pg.disk_delete_files(eid, d)
                dropped += 1
                continue
            try:
                ids = torch.from_numpy(
                    _np.fromfile(idpath, dtype=_np.int64).reshape(1, -1))
                rec = {
                    "id": eid, "bundle": None, "ids": ids,
                    "pos": int(meta["pos"]), "wb": int(meta["wb"]),
                    "prompt_boundary": int(meta["prompt_boundary"]),
                    "snap_wb": meta["snap_wb"],
                    "lora_id": meta.get("lora_id", 0), "salt": meta.get("salt", ""),
                    "last_used": float(meta.get("saved_at", time.time())),
                    "hits": 0, "bytes": int(meta["bytes"]), "tier": "disk",
                }
                self.entries[eid] = rec
                self.disk_total += rec["bytes"]
                kept += 1
            except Exception:
                self.pg.disk_delete_files(eid, d)
                dropped += 1
        # Orphan cleanup: temps + shard/id files without a kept index entry.
        for p in _glob.glob(os.path.join(d, "*.tmp")):
            try:
                os.remove(p)
            except Exception:
                pass
        for p in _glob.glob(os.path.join(d, "*.pt")) + _glob.glob(os.path.join(d, "*.ids")):
            eid = os.path.basename(p).split(".")[0]
            if eid not in self.entries:
                try:
                    os.remove(p)
                except Exception:
                    pass
        while self.disk_total > self.disk_cap:
            if not self._evict_coldest_disk("DISK cap (index restore)"):
                break
        xlogger.info(
            f"[prompt-disk] persistent index restored: {kept} lineages "
            f"({self.disk_total / 2**20:.0f}/{self.disk_cap / 2**20:.0f} MB), "
            f"{dropped} dropped (model/setting change or corrupt); cap at {d}"
        )

    def _disk_write_index(self, rec):
        """Write the tiny identification files (.ids raw int64 + .meta.json).
        The K/V shard files were already written by disk_save_bundle."""
        import json as _json
        eid = rec["id"]
        d = self.disk_dir
        files = {}
        for name in os.listdir(d):
            if name.startswith(eid + ".") and name.endswith(".pt"):
                files[name] = os.path.getsize(os.path.join(d, name))
        meta = {
            "version": 1, "model_key": self.model_key, "fp": self.fingerprint,
            "pos": rec["pos"], "wb": rec["wb"],
            "prompt_boundary": rec["prompt_boundary"], "snap_wb": rec["snap_wb"],
            "lora_id": rec.get("lora_id", 0), "salt": rec.get("salt", ""),
            "bytes": rec["bytes"], "saved_at": time.time(), "files": files,
        }
        rec["ids"].contiguous().view(-1).numpy().tofile(os.path.join(d, f"{eid}.ids"))
        tmp = os.path.join(d, f"{eid}.meta.json.tmp")
        with open(tmp, "w") as f:
            _json.dump(meta, f)
        os.replace(tmp, os.path.join(d, f"{eid}.meta.json"))

    def _persist_to_disk(self, rec):
        """Write a RAM-resident bundle to the disk tier and free the host copies.
        On success rec becomes a disk entry (bundle=None); on failure files are
        removed and the bundle dropped. Caller adjusts the byte totals."""
        eid = rec["id"]
        try:
            if not self.pg.disk_save_bundle(rec["bundle"], self.disk_dir):
                raise IOError("rank shard save failed")
            self._disk_write_index(rec)
        except Exception as e:
            self.pg.disk_delete_files(eid, self.disk_dir)
            xlogger.warning(
                f"[prompt-disk] save failed ({type(e).__name__}: {e}); "
                f"lineage discarded"
            )
            try:
                self.pg.drop_offload_bundle(rec["bundle"])
            except Exception:
                pass
            return False
        try:
            self.pg.drop_offload_bundle(rec["bundle"])
        except Exception:
            pass
        rec["bundle"] = None
        rec["tier"] = "disk"
        rec["last_used"] = time.time()
        return True

    def _disk_make_room(self, size):
        while self.disk_total + size > self.disk_cap:
            if not self._evict_coldest_disk("DISK cap"):
                break

    def _evict_coldest_disk(self, reason):
        disk = [k for k, r in self.entries.items() if r["tier"] == "disk"]
        if not disk:
            return False
        eid = min(disk, key=lambda k: (self.entries[k]["last_used"],
                                       self.entries[k]["hits"]))
        self.drop(eid, reason)
        return True

    def materialize(self, rec):
        """Return a restore-ready bundle for a cold record: RAM entries carry
        theirs; DISK entries read every rank's shard back into host RAM (parallel
        batched reads). None on failure -- the caller drops the entry."""
        if rec["tier"] != "disk" or rec.get("bundle") is not None:
            return rec.get("bundle")
        t0 = time.perf_counter()
        bundle = self.pg.disk_load_bundle(rec["id"], self.disk_dir, rec)
        if bundle is None:
            return None
        rec["bundle"] = bundle
        dt = (time.perf_counter() - t0) * 1000
        xlogger.info(
            f"[prompt-disk] read {rec['bytes'] / 2**20:.0f} MB lineage "
            f"{str(rec['id'])[:8]} from disk in {dt:.0f} ms"
        )
        return bundle

    def match(self, ids_cpu, min_len, lora_id=0, salt=""):
        """Best restorable prefix among cold lineages: (record, match_len, p) or
        None. Generating at a shared prefix t needs the SWA window
        [max(0, t - sw), t], so a candidate is restorable only when the ring that
        will serve it (the FINAL live ring, or the prompt-boundary snapshot ring)
        covers that whole window -- the same validity rule as cross-slot clones
        and the own-partial rewind. Accepting on `p > wb` / `match >= snap_wb`
        alone admitted candidates the restore path then rejected on window
        coverage, wasting the disk read + H2D restore and still re-prefilling
        everything (server.log 2026-12-23 05:34: restored 14125 tok, then
        prefilling 12555 new). Only lineages with the SAME adapter identity
        (§13) AND the SAME tenant cache_salt match -- cross-tenant requests
        never hit, so TTFT cannot probe another tenant's cached prompts."""
        n = ids_cpu.shape[-1]
        sw = 0
        for _src in (getattr(getattr(self.pg, "model", None), "config", None),
                     getattr(self.pg, "cache", None)):
            sw = getattr(_src, "sliding_window", 0) or 0
            if sw:
                break
        best = None
        for rec in self.entries.values():
            if rec.get("lora_id", 0) != lora_id:
                continue
            if rec.get("salt", "") != salt:
                continue
            m = min(rec["ids"].shape[-1], n, rec["pos"])
            if m < min_len:
                continue
            match = _prefix_match_len(ids_cpu, rec["ids"], m)
            p = min(match, rec["pos"])
            # Restorable if the FINAL live ring covers the SWA window at p, OR --
            # when generation shifted the ring past the divergence (long
            # conversations) -- the prompt-boundary snapshot ring covers the SWA
            # window at the shared prefix. The snapshot is what makes a cold
            # thought-stripped continuation of a LONG chat restore its document
            # instead of re-prefilling it.
            snap_ok = (rec["snap_wb"] is not None and rec["prompt_boundary"] > 0
                       and max(0, match - sw) >= rec["snap_wb"])
            accepted = match >= min_len and (max(0, p - sw) >= rec["wb"] or snap_ok)
            # Boundary-document fallback (2026-12-06): a re-rendered / thought-stripped
            # continuation diverges from the FULL cached history early (match < min_len,
            # or the final ring shifted past it), yet still shares the lineage's
            # prompt-boundary DOCUMENT prefix. Match against that prefix and let the
            # restore rewind to the boundary snapshot + prefill only the re-rendered
            # tail. This ONLY widens candidate SELECTION -- the restore still validates
            # SWA window coverage before reusing any K/V, so it cannot serve stale state.
            if not accepted and rec["snap_wb"] is not None and rec["prompt_boundary"] > 0:
                bm = min(rec["prompt_boundary"], n, rec["pos"])
                bmatch = _prefix_match_len(ids_cpu, rec["ids"], bm)
                # Same window rule as the primary path: the boundary snapshot
                # ring must cover [max(0, bmatch - sw), bmatch], not merely
                # reach bmatch itself.
                if bmatch >= min_len and max(0, bmatch - sw) >= rec["snap_wb"]:
                    match = bmatch
                    p = min(bmatch, rec["pos"])
                    accepted = True
            if not accepted:
                continue
            if (best is None or match > best[1]
                    or (match == best[1] and best[0]["tier"] == "disk"
                        and rec["tier"] == "ram")):
                best = (rec, match, p)
        return best

    def find_identical(self, ids, pos, wb, prompt_boundary, lora_id, salt, snap_wb):
        """Return an existing entry identical to this lineage (same tokens, adapter,
        tenant and cache state), or None. Lets _offload_slot skip the expensive D2H
        pack when the lineage is already cold-stored -- cross-tenant churn evicts the
        same idle lineage repeatedly. Mirrors put()'s duplicate key exactly."""
        for existing in self.entries.values():
            if (existing.get("lora_id", 0) == lora_id
                    and existing.get("salt", "") == salt
                    and existing["pos"] == pos
                    and existing["wb"] == wb
                    and existing["prompt_boundary"] == prompt_boundary
                    and existing["snap_wb"] == snap_wb
                    and existing["ids"].shape[-1] == ids.shape[-1]
                    and torch.equal(existing["ids"].reshape(-1), ids.reshape(-1))):
                return existing
        return None

    def put(self, bundle, ids, pos, wb, prompt_boundary, force_disk=False):
        """Store a successful offload bundle: RAM tier when it fits the RAM cap,
        else the DISK tier when enabled (VRAM+DISK mode, or an entry too big for
        RAM). Evicts the coldest entries to fit the caps. Returns the record, or
        None when skipped (no tier can hold it / write failed).
        force_disk=True (shutdown flush) skips the RAM tier entirely."""
        size = bundle["bytes"]
        eid = bundle["entry_id"]
        # The boundary snapshot's ring origin (None when the lineage had no snapshot):
        # match() uses it to accept long-conversation lineages whose final ring shifted
        # past the shared prefix but whose snapshot can still rewind to it.
        local_snap = bundle.get("local_snap")
        snap_wb = local_snap[1] if local_snap is not None else None
        # Duplicate suppression: an identical cached lineage (same tokens, adapter
        # and cache state) is never stored twice -- greedy retries / identical
        # concurrent prompts would otherwise burn 2x RAM/disk for the same K/V.
        # A same prompt with a DIFFERENT generation is a distinct lineage (different
        # K/V past the prompt boundary) and is kept. Checked before any eviction so
        # a duplicate never displaces a cold entry.
        lora_id = bundle.get("lora_id", 0)
        salt = bundle.get("salt", "")
        for existing in self.entries.values():
            if (existing.get("lora_id", 0) == lora_id
                    and existing.get("salt", "") == salt
                    and existing["pos"] == pos
                    and existing["wb"] == wb
                    and existing["prompt_boundary"] == prompt_boundary
                    and existing["snap_wb"] == snap_wb
                    and existing["ids"].shape[-1] == ids.shape[-1]
                    and torch.equal(existing["ids"].reshape(-1), ids.reshape(-1))):
                self.pg.drop_offload_bundle(bundle)
                self.touch(existing)
                self.n_dup += 1
                xlogger.info(
                    f"[prompt-offload] duplicate lineage skipped ({pos} tok, "
                    f"{size / 2**20:.0f} MB) -- identical to cached "
                    f"{str(existing['id'])[:8]} ({existing['tier'].upper()})"
                )
                return None
        rec = {
            "id": eid, "bundle": bundle, "ids": ids, "pos": pos, "wb": wb,
            "prompt_boundary": prompt_boundary, "snap_wb": snap_wb,
            "lora_id": bundle.get("lora_id", 0), "salt": salt,
            "last_used": time.monotonic(), "hits": 0, "bytes": size,
            "tier": "ram",
        }
        if not force_disk and self.cap > 0 and size <= self.cap:
            while self.total + size > self.cap:
                if not self._evict_coldest("RAM cap"):
                    break
            self.entries[eid] = rec
            self.total += size
            self.n_offload += 1
            return rec
        if self.disk_dir and size <= self.disk_cap:
            self._disk_make_room(size)
            if self._persist_to_disk(rec):
                self.entries[eid] = rec
                self.disk_total += size
                self.n_offload += 1
                xlogger.info(
                    f"[prompt-disk] lineage -> DISK ({pos} tok, "
                    f"{size / 2**20:.0f} MB); store "
                    f"{self.disk_total / 2**20:.0f}/{self.disk_cap / 2**20:.0f} MB, "
                    f"{sum(1 for r in self.entries.values() if r['tier'] == 'disk')} "
                    f"entries"
                )
                return rec
            return None
        self.pg.drop_offload_bundle(bundle)
        xlogger.info(
            f"[prompt-offload] skip: lineage {size / 2**20:.0f} MB exceeds the "
            f"cold-tier caps (RAM {self.cap / 2**20:.0f} MB, "
            f"DISK {self.disk_cap / 2**20:.0f} MB)"
        )
        return None

    def make_room(self, est_bytes):
        """Evict coldest entries BEFORE an offload allocates, so the store fits
        both the configured cap and PHYSICAL host RAM. The offload transiently
        holds ~2x the bundle (pinned staging + the stored copy) on top of live
        ring snapshots / prefill scratch, so require MemAvailable headroom beyond
        the bundle itself. Returns False when the offload must be skipped
        (nothing left to evict and still short) -- the caller degrades to a full
        re-prefill. Without this, a near-full store + one post-prefill ring
        snapshot OOM-killed a TP worker (2026-11-26 server.log 18:06:42)."""
        hard_cap = max(self.cap, self.disk_cap)
        if est_bytes > hard_cap:
            xlogger.info(
                f"[prompt-offload] skip: lineage ~{est_bytes / 2**20:.0f} MB "
                f"exceeds the cold-tier caps (RAM {self.cap / 2**20:.0f} MB, "
                f"DISK {self.disk_cap / 2**20:.0f} MB)"
            )
            return False   # entry alone exceeds every tier's whole cap
        if self.cap > 0:
            while self.total + est_bytes > self.cap:
                if not self._evict_coldest("RAM cap (pre-offload)"):
                    break
        margin = int(os.environ.get("EXL2_OFFLOAD_RAM_MARGIN_MB", "8192")) * 2**20
        need = 2 * est_bytes + margin
        avail = _mem_available_bytes()
        while avail is not None and avail < need and self.entries:
            # _evict_coldest returns False when there is no RAM-tier entry to
            # evict (always, for the V2 split store -- entries are disk-only and
            # hold no host RAM). Without this break the loop spun forever
            # re-reading MemAvailable and wedged the scheduler thread.
            if not self._evict_coldest("host RAM headroom"):
                break
            avail = _mem_available_bytes()
        if avail is not None and avail < need:
            xlogger.warning(
                f"[prompt-offload] skip: host RAM headroom {avail / 2**20:.0f} MB "
                f"< {need / 2**20:.0f} MB needed (store {self.total / 2**20:.0f} MB, "
                f"{len(self.entries)} entries); lineage will re-prefill"
            )
            return False
        return True

    def _evict_coldest(self, reason):
        """Evict the coldest RAM entry: tier it to DISK when enabled (same LRU
        semantics as the RAM cap), else drop it. False when no RAM entry exists."""
        ram = [k for k, r in self.entries.items() if r["tier"] == "ram"]
        if not ram:
            return False
        eid = min(ram, key=lambda k: (self.entries[k]["last_used"],
                                      self.entries[k]["hits"]))
        rec = self.entries[eid]
        if self.disk_dir and rec["bytes"] <= self.disk_cap:
            self._disk_make_room(rec["bytes"])
            if self._persist_to_disk(rec):
                self.total -= rec["bytes"]
                self.disk_total += rec["bytes"]
                self.n_evict += 1
                xlogger.info(
                    f"[prompt-offload] tier RAM -> DISK {str(eid)[:8]} "
                    f"({rec['pos']} tok, {rec['bytes'] / 2**20:.0f} MB): {reason}"
                )
                return True
        self.drop(eid, reason)
        return True

    def drop(self, eid, reason=""):
        rec = self.entries.pop(eid, None)
        if rec is None:
            return
        if rec["tier"] == "ram":
            self.total -= rec["bytes"]
        else:
            self.disk_total -= rec["bytes"]
        if rec.get("bundle") is not None:
            try:
                self.pg.drop_offload_bundle(rec["bundle"])
            except Exception:
                pass
        if rec["tier"] == "disk":
            self.pg.disk_delete_files(eid, self.disk_dir)
        self.n_evict += 1
        xlogger.info(
            f"[prompt-offload] evict {rec['tier'].upper()} lineage {str(eid)[:8]} "
            f"({rec['pos']} tok, {rec['bytes'] / 2**20:.0f} MB)"
            f"{': ' + reason if reason else ''}; store "
            f"RAM {self.total / 2**20:.0f}/{self.cap / 2**20:.0f} MB, "
            f"DISK {self.disk_total / 2**20:.0f}/{self.disk_cap / 2**20:.0f} MB, "
            f"{len(self.entries)} entries"
        )

    def consume(self, eid):
        """Remove a record whose lineage was FULLY restored into a VRAM row: the
        row owns the K/V again and the ring snapshot was re-attached, so the cold
        copies (worker storage + parent tensors + disk files) are freed."""
        rec = self.entries.pop(eid, None)
        if rec is None:
            return
        if rec["tier"] == "ram":
            self.total -= rec["bytes"]
        else:
            self.disk_total -= rec["bytes"]
        if rec.get("bundle") is not None:
            try:
                self.pg.drop_offload_bundle(rec["bundle"])
            except Exception:
                pass
        if rec["tier"] == "disk":
            self.pg.disk_delete_files(eid, self.disk_dir)

    def touch(self, rec):
        # Per-tier clocks: RAM entries order by monotonic time, DISK entries by
        # wall time (each tier's eviction compares only within its own tier).
        rec["last_used"] = time.time() if rec["tier"] == "disk" else time.monotonic()
        rec["hits"] += 1

    def clear(self):
        for eid in list(self.entries):
            self.drop(eid)

    def tier_all_to_disk(self):
        """Shutdown flush: persist every RAM-resident lineage to disk, hottest
        first, so if the disk cap runs out the COLDEST lineages are the ones
        dropped. Entries too big for the disk cap, or left over after it fills,
        are dropped (their bundles freed)."""
        if not self.disk_dir:
            return
        ram = sorted(
            (r for r in self.entries.values() if r["tier"] == "ram"),
            key=lambda r: (r["last_used"], r["hits"]), reverse=True,
        )
        persisted = dropped = 0
        for rec in ram:
            size = rec["bytes"]
            if size > self.disk_cap or self.disk_total + size > self.disk_cap:
                # Disk full (or entry too big): drop this and the remaining
                # colder lineages -- never evict what the flush just persisted.
                self.drop(rec["id"], "shutdown flush: DISK full")
                dropped += 1
                continue
            if self._persist_to_disk(rec):
                self.total -= size
                self.disk_total += size
                persisted += 1
            else:
                self.drop(rec["id"], "shutdown flush: write failed")
                dropped += 1
        xlogger.info(
            f"[prompt-disk] shutdown flush: {persisted} RAM lineages -> DISK, "
            f"{dropped} dropped; DISK "
            f"{self.disk_total / 2**20:.0f}/{self.disk_cap / 2**20:.0f} MB"
        )

    def release(self, keep_disk=True):
        """Free in-memory state at generator close. keep_disk=True (persistent
        tier) leaves disk-tier FILES on disk for the next session's index
        restore; RAM bundles' worker storage is freed best-effort (workers may
        already be gone)."""
        for eid, rec in list(self.entries.items()):
            if rec.get("bundle") is not None:
                try:
                    self.pg.drop_offload_bundle(rec["bundle"])
                except Exception:
                    pass
            if rec["tier"] == "disk" and not keep_disk:
                try:
                    self.pg.disk_delete_files(eid, self.disk_dir)
                except Exception:
                    pass
        self.entries.clear()
        self.total = 0
        self.disk_total = 0


class _SplitPromptStore(_ColdPromptStore):
    """Second-generation prompt-cache store (opt-in via prompt_cache_v2_*).

    NO RAM tier: offloaded lineages go straight to disk and the host copies are
    freed immediately. The two disk roles are split across user-chosen paths:

      METADATA (prompt_cache_v2_metadata_path, SSD/NVMe): the lookup index --
           one consolidated index.json + one tiny raw-int64 token-ids file per
           lineage. Matching reads ONLY the in-RAM index rebuilt from these at
           startup; high-IOPS small reads are cheap on this path.
      DATA (prompt_cache_v2_data_path, high-bandwidth low-IOPS volume such as a
           RAID0 HDD array): the multi-GB K/V payloads -- one large shard file
           per rank per lineage, written/read sequentially with all ranks in
           parallel (the KV never crosses the process pipes). Few large
           sequential I/Os per lineage; no small random writes on the array.

    Durability: payload shards are fsynced after write and the SSD index is
    replaced atomically (tmp + rename + fsync), so the store survives restarts
    AND hard reboots; a torn write degrades to a dropped lineage (re-prefill),
    never a failed job. The index is restored at startup and the whole live
    VRAM cache is flushed here at shutdown (same contract as the first system's
    persistent disk tier). Lineages are invalidated ONLY by a model change or a
    setting change captured in the cache fingerprint.

    Enabling this store DISABLES the first system (RAM offload + single-path
    disk tier). Eviction is LRU (oldest last_used, then fewest hits) under the
    hard data cap; duplicate lineages are suppressed exactly as in the first
    system. Inherits match()/touch()/eviction plumbing from _ColdPromptStore
    with cap=0, so no RAM tier ever holds a bundle."""

    def __init__(self, pg, meta_dir, data_dir, cap_mb, model_key="",
                 fingerprint=""):
        self.meta_dir = meta_dir
        self._index_entries = {}
        self._meta_ok = True
        try:
            os.makedirs(meta_dir, exist_ok=True)
        except Exception as e:
            xlogger.warning(
                f"[prompt-v2] metadata path unusable ({type(e).__name__}: {e}); "
                f"split store disabled"
            )
            self._meta_ok = False
        super().__init__(pg, 0, data_dir if self._meta_ok else None, cap_mb,
                         model_key=model_key, persist=True,
                         fingerprint=fingerprint)

    # ------------------------------------------------------- SSD index helpers

    @staticmethod
    def _fsync_path(path):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _rewrite_index(self):
        """Atomically replace the consolidated SSD index (tmp + rename + fsync).
        One small SSD write per put/drop -- never touches the HDD array."""
        import json as _json
        md = self.meta_dir
        payload = {
            "version": 1, "model_key": self.model_key, "fp": self.fingerprint,
            "entries": self._index_entries,
        }
        tmp = os.path.join(md, "index.json.tmp")
        with open(tmp, "w") as f:
            _json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(md, "index.json"))
        self._fsync_path(md)

    def _delete_meta(self, eid):
        self._index_entries.pop(eid, None)
        try:
            os.remove(os.path.join(self.meta_dir, f"{eid}.ids"))
        except Exception:
            pass
        self._rewrite_index()

    def _load_disk_index(self):
        """Rebuild the in-RAM index from the SSD metadata path; validate every
        lineage's HDD shard files (presence + recorded sizes). A model_key or
        fingerprint mismatch wipes BOTH paths (model/setting change). Orphans
        (payloads without an index entry, stale temps) are removed."""
        import glob as _glob
        import json as _json
        import numpy as _np
        d = self.disk_dir
        md = self.meta_dir
        self.entries.clear()
        self.total = 0
        self.disk_total = 0
        self._index_entries = {}
        index = {}
        try:
            with open(os.path.join(md, "index.json")) as f:
                index = _json.load(f)
        except Exception:
            index = {}
        wiped = False
        if (index.get("model_key", self.model_key) != self.model_key
                or index.get("fp", self.fingerprint) != self.fingerprint):
            for pat in ("*.m.pt", "*.r*.pt", "*.tmp"):
                for p in _glob.glob(os.path.join(d, pat)):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
            for pat in ("*.ids", "*.tmp", "index.json"):
                for p in _glob.glob(os.path.join(md, pat)):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
            index = {}
            wiped = True
        kept = dropped = 0
        for eid, meta in (index.get("entries") or {}).items():
            files = meta.get("files") or {}
            idpath = os.path.join(md, f"{eid}.ids")
            ok = bool(files) and os.path.isfile(idpath)
            for name, sz in files.items():
                p = os.path.join(d, name)
                if not os.path.isfile(p) or os.path.getsize(p) != sz:
                    ok = False
                    break
            if not ok:
                self.pg.disk_delete_files(eid, d)
                try:
                    os.remove(idpath)
                except Exception:
                    pass
                dropped += 1
                continue
            try:
                ids = torch.from_numpy(
                    _np.fromfile(idpath, dtype=_np.int64).reshape(1, -1))
                rec = {
                    "id": eid, "bundle": None, "ids": ids,
                    "pos": int(meta["pos"]), "wb": int(meta["wb"]),
                    "prompt_boundary": int(meta["prompt_boundary"]),
                    "snap_wb": meta["snap_wb"],
                    "lora_id": meta.get("lora_id", 0),
                    "salt": meta.get("salt", ""),
                    "last_used": float(meta.get("saved_at", time.time())),
                    "hits": 0, "bytes": int(meta["bytes"]), "tier": "disk",
                }
                self.entries[eid] = rec
                self._index_entries[eid] = meta
                self.disk_total += rec["bytes"]
                kept += 1
            except Exception:
                self.pg.disk_delete_files(eid, d)
                try:
                    os.remove(idpath)
                except Exception:
                    pass
                dropped += 1
        # Orphan cleanup on both paths.
        for p in (_glob.glob(os.path.join(d, "*.tmp"))
                  + _glob.glob(os.path.join(md, "*.tmp"))):
            try:
                os.remove(p)
            except Exception:
                pass
        for p in _glob.glob(os.path.join(d, "*.pt")):
            eid = os.path.basename(p).split(".")[0]
            if eid not in self.entries:
                try:
                    os.remove(p)
                except Exception:
                    pass
        for p in _glob.glob(os.path.join(md, "*.ids")):
            eid = os.path.basename(p)[: -len(".ids")]
            if eid not in self.entries:
                try:
                    os.remove(p)
                except Exception:
                    pass
        while self.disk_total > self.disk_cap:
            if not self._evict_coldest_disk("DATA cap (index restore)"):
                break
        self._rewrite_index()
        xlogger.info(
            f"[prompt-v2] persistent index restored: {kept} lineages "
            f"({self.disk_total / 2**20:.0f}/{self.disk_cap / 2**20:.0f} MB), "
            f"{dropped} dropped"
            + ("; MODEL/SETTING CHANGE: previous cache wiped" if wiped else "")
            + f"; metadata at {md}, data at {d}"
        )

    def _disk_write_index(self, rec):
        """Write the tiny identification files to the SSD metadata path: raw
        int64 token ids + the consolidated index entry. The K/V shard files were
        already written (and fsynced) on the data volume by disk_save_bundle."""
        eid = rec["id"]
        d = self.disk_dir
        md = self.meta_dir
        files = {}
        for name in os.listdir(d):
            if name.startswith(eid + ".") and name.endswith(".pt"):
                files[name] = os.path.getsize(os.path.join(d, name))
        rec["ids"].contiguous().view(-1).numpy().tofile(
            os.path.join(md, f"{eid}.ids"))
        self._index_entries[eid] = {
            "pos": rec["pos"], "wb": rec["wb"],
            "prompt_boundary": rec["prompt_boundary"], "snap_wb": rec["snap_wb"],
            "lora_id": rec.get("lora_id", 0), "salt": rec.get("salt", ""),
            "bytes": rec["bytes"], "saved_at": time.time(), "files": files,
        }
        self._rewrite_index()

    def _persist_to_disk(self, rec):
        """Write a bundle straight to the data volume (no RAM tier): rank shards
        in parallel, fsync for reboot durability, then the SSD index. Host copies
        are freed immediately on success; on failure everything is removed and
        the bundle dropped (failure-soft, never a failed job)."""
        eid = rec["id"]
        try:
            if not self.pg.disk_save_bundle(rec["bundle"], self.disk_dir):
                raise IOError("rank shard save failed")
            for name in os.listdir(self.disk_dir):
                if name.startswith(eid + ".") and name.endswith(".pt"):
                    self._fsync_path(os.path.join(self.disk_dir, name))
            self._fsync_path(self.disk_dir)
            self._disk_write_index(rec)
        except Exception as e:
            self.pg.disk_delete_files(eid, self.disk_dir)
            self._delete_meta(eid)
            xlogger.warning(
                f"[prompt-v2] save failed ({type(e).__name__}: {e}); "
                f"lineage discarded"
            )
            try:
                self.pg.drop_offload_bundle(rec["bundle"])
            except Exception:
                pass
            return False
        try:
            self.pg.drop_offload_bundle(rec["bundle"])
        except Exception:
            pass
        rec["bundle"] = None
        rec["tier"] = "disk"
        rec["last_used"] = time.time()
        return True

    def drop(self, eid, reason=""):
        rec = self.entries.get(eid)
        super().drop(eid, reason)
        if rec is not None and rec["tier"] == "disk":
            self._delete_meta(eid)

    def consume(self, eid):
        rec = self.entries.get(eid)
        super().consume(eid)
        if rec is not None and rec["tier"] == "disk":
            self._delete_meta(eid)

    def release(self, keep_disk=True):
        if not keep_disk:
            for eid in list(self.entries):
                try:
                    os.remove(os.path.join(self.meta_dir, f"{eid}.ids"))
                except Exception:
                    pass
            self._index_entries = {}
            try:
                os.remove(os.path.join(self.meta_dir, "index.json"))
            except Exception:
                pass
        super().release(keep_disk)


class _Slot:
    """One cache row of the multi-batch scheduler: the live job (if any) plus the
    slot's append-only prompt-cache lineage. The lineage survives job completion so
    a chat continuation admitted to the same slot reuses its K/V; a job whose prompt
    does not extend the lineage resets the row (never cross-contaminates)."""

    def __init__(self):
        self.job = None
        self.state = None
        self.active = False
        self.cached_ids = None
        self.cached_pos = 0
        self.cache_valid = False
        self.prompt_boundary = 0
        self.cached_tokens = 0
        # Adapter identity of the cached lineage (0 = base, §13): K/V differs across
        # LoRA states, so reuse/clone/restore only ever match the same identity.
        self.cached_lora = 0
        # Tenant namespace of the cached lineage: reuse/clone/restore only match the
        # same cache_salt (cross-tenant isolation; empty = default shared namespace).
        self.cached_salt = ""
        # RAM-offload tiering stats: which idle lineage to evict first when a new
        # job needs the row (oldest / least-used). Unused when offload is disabled.
        self.last_used = 0.0
        self.hits = 0


class _BatchJobState:
    """Per-job generation bookkeeping for the batched token loop (mirrors the local
    variables of the sequential _run_job_mp_mtp_impl)."""

    def __init__(self, job, time_start, time_prefill):
        self.job = job
        self.stop_tokens = {t for t in job.stop_conditions if isinstance(t, int)}
        self.matcher = _StopStringMatcher(
            [t for t in job.stop_conditions if isinstance(t, str)],
            _ThoughtPhaseGate(job.gen_settings),
        )
        self.gen_ids: List[int] = []
        self.all_ids: List[int] = []
        self.seq_ids = job.input_ids.clone()
        self.emitted = ""
        self.new_tokens = 0
        self.time_start = time_start
        self.time_prefill = time_prefill
        self.time_gen_start = time.perf_counter()

    def decode_full(self, tokenizer) -> str:
        if not self.gen_ids:
            return ""
        return tokenizer.decode(
            torch.tensor([self.gen_ids], dtype=torch.long),
            decode_special_tokens=self.job.decode_special_tokens,
        )[0]

    def pending_text(self, tokenizer) -> str:
        full = self.decode_full(tokenizer)
        return full[len(self.emitted):] if full.startswith(self.emitted) else ""


class ExLlamaV2ForkGeneratorAsync:
    """
    Async wrapper running fork TP/MTP jobs sequentially on a worker thread.
    See module docstring for the supported paths.
    """

    def __init__(
        self,
        model,
        cache,
        tokenizer: ExLlamaV2Tokenizer,
        tp_group=None,
        mtp_drafter=None,
        mtp_window: int = 6,
        max_batch: int = 1,
        prompt_cache_offload: bool = False,
        prompt_cache_ram_limit_mb: int = 8192,
        prompt_cache_disk_path: str = "",
        prompt_cache_disk_limit_mb: int = 102400,
        prompt_cache_v2_metadata_path: str = "",
        prompt_cache_v2_data_path: str = "",
        prompt_cache_v2_limit_mb: int = 512000,
        priority_queue: bool = False,
        batch_window_ms: int = 50,
        batch_window_max_tokens: int = 4096,
        priority_max_wait_ms: int = 30000,
        reprocess_min_tokens: int = 8192,
        reprocess_strikes: int = 2,
        reprocess_window_s: int = 300,
        reprocess_hold_ms: int = 5000,
        reprocess_max_wait_ms: int = 120000,
        max_reprocess_tokens: int = 0,
        priority_preempt: bool = False,
        bn_max_inflight: int = 0,
    ):
        self.tokenizer = tokenizer
        # Append-only prompt cache (MP MTP): token ids whose K/V is live in the cache.
        # The SWA ring is not rewind-safe, so reuse is restricted to prompts that
        # strictly EXTEND this sequence (chat continuations); anything else resets.
        self._cached_ids = None
        self._cached_pos = 0
        self._cache_valid = False
        self._cached_lora = 0
        self._cached_salt = ""
        # Prompt-boundary ring snapshot position = the PREVIOUS job's prompt length.
        # Clients that re-render generated history (e.g. strip thought channels)
        # diverge exactly there (the latest assistant turn); the saved SWA ring lets
        # us rewind to it exactly and prefill only the last rendered turn + the new
        # message, keeping the whole earlier conversation cached.
        self._prompt_boundary = 0
        self.tp_group = tp_group
        self.mtp_drafter = mtp_drafter
        self.mtp_window = mtp_window
        self.mp = tp_group is not None
        # Hybrid recurrent backbone (Qwen3.5 / Qwen3.8 GDN): the per-slot state is
        # destructive -- it cannot be truncated to a prefix or rewound without the
        # verify staging. Prompt-cache partial reuse / boundary rewind / truncated
        # clone are gated OFF for it (reset + re-prefill instead); full-lineage
        # clone/restore carry the recurrent state with the K/V.
        self._hybrid = (
            self.mp and getattr(tp_group.cache, "gdn_conv_states", None) is not None
            and len(tp_group.cache.gdn_conv_states) > 0
            and tp_group.cache.gdn_conv_states[0] is not None
        )

        if self.mp:
            self.streaming = ExLlamaV2StreamingGenerator(
                _MPModelAdapter(tp_group), _MPCacheProxy(tp_group), tokenizer
            )
        else:
            self.streaming = ExLlamaV2StreamingGenerator(
                model,
                cache,
                tokenizer,
                mtp_drafter=mtp_drafter,
                num_speculative_tokens=mtp_window,
            )

        # Multi-batch (MP + MTP only): one cache row (slot) per concurrent job, batched
        # graphed verify rounds, per-slot prompt cache. max_batch == 1 keeps the verified
        # sequential path below untouched.
        self.max_batch = int(max_batch) if (self.mp and mtp_drafter is not None) else 1

        # Priority prompt scheduler (multi-batch only): shortest-prompt-first admission
        # plus a small micro-batch window that collects arriving short prompts so they
        # admit together. Long prompts rank last; priority_max_wait_ms ages them forward
        # to bound starvation. Off => FIFO admission, unchanged.
        self.priority_queue = bool(priority_queue) and self.max_batch > 1
        self.batch_window_ms = max(0, int(batch_window_ms))
        self.batch_window_max_tokens = max(1, int(batch_window_max_tokens))
        self.priority_max_wait_ms = max(0, int(priority_max_wait_ms))
        # Reprocess-abuse penalty: long prompts that repeatedly FULLY re-prefill (cache
        # miss every reply — e.g. a 20k document re-sent each turn) are deprioritized
        # behind well-behaved traffic and held briefly before admission. Tracked by
        # prompt fingerprint (256-token prefix hash ONLY — no length bucket), so a
        # growing conversation and edited variants of the same document count together
        # across turns; genuinely new documents (different prefix) are not penalized.
        self.reprocess_min_tokens = max(1024, int(reprocess_min_tokens))
        self.reprocess_strikes = max(1, int(reprocess_strikes))
        self.reprocess_window_s = max(1, int(reprocess_window_s))
        self.reprocess_hold_ms = max(0, int(reprocess_hold_ms))
        self.reprocess_max_wait_ms = max(0, int(reprocess_max_wait_ms))
        # Hard full-prefill cap (opt-in, default 0 = off): ANY prompt longer than
        # this that would prefill from scratch (brand-new or full re-process) is
        # rejected with FullReprocessExceededError -> HTTP 400. Partial reuse
        # paths (extend / boundary restore / prefix rewind / clone / cold
        # restore) are never gated, so conversations grow past the cap naturally
        # and edits keep working. EXL2_MAX_REPROCESS_TOKENS overrides config.
        self.max_reprocess_tokens = max(0, int(os.environ.get(
            "EXL2_MAX_REPROCESS_TOKENS", str(max_reprocess_tokens))))
        if self.max_reprocess_tokens > 0:
            xlogger.info(
                f"MP MTP prompt cache: full prefills capped at "
                f"{self.max_reprocess_tokens} tokens (longer from-scratch prefills "
                f"are rejected with HTTP 400; partial reuse / growth unaffected)"
            )
        self.priority_preempt = bool(priority_preempt)
        self._reprocess_hits = {}
        # EXL2_SCHED_DEBUG=1: confirm whether priority/preempt are actually active.
        # priority_queue is gated by max_batch>1; preemption also requires priority_queue,
        # so at max_batch==1 both are inert regardless of the config flags.
        if os.environ.get("EXL2_SCHED_DEBUG", "0") == "1":
            xlogger.info(
                f"[sched] max_batch={self.max_batch} priority_queue={self.priority_queue} "
                f"priority_preempt={self.priority_preempt} "
                f"(config priority_queue={bool(priority_queue)} preempt={bool(priority_preempt)}); "
                f"preempt_active={self.priority_queue and self.priority_preempt}"
            )
        if self.priority_queue:
            xlogger.info(
                f"Priority prompt scheduler: shortest-first, batch window "
                f"{self.batch_window_ms} ms (<= {self.batch_window_max_tokens} tok), "
                f"max wait {self.priority_max_wait_ms} ms; reprocess penalty >= "
                f"{self.reprocess_min_tokens} tok x{self.reprocess_strikes} strikes/"
                f"{self.reprocess_window_s}s, hold {self.reprocess_hold_ms} ms"
            )

        # Prompt-cache RAM offload (opt-in, EXPERIMENTAL): a capped host-RAM cold tier
        # for idle lineages, on both the sequential and multi-batch MP+MTP paths.
        # EXL2_PROMPT_OFFLOAD=0 is a debug kill switch. DFlash IS supported: the
        # bundle carries its aux-fed draft context row (export_row/import_row, no
        # gather shadow) so a cold restore resumes drafting without re-prefilling
        # the aux context. Built-in MTP IS supported: the bundle carries the
        # drafter's own KV row (+ the hybrid GDN recurrent state when present);
        # hybrid lineages restore only at their full committed position (recurrent
        # state cannot be truncated). Off => paths unchanged.
        # Cold tiers: RAM (prompt_cache_offload) and/or DISK (user-configured
        # prompt_cache_disk_path). VRAM+DISK runs with prompt_cache_offload false
        # (or EXL2_PROMPT_RAM_LIMIT_MB=0); VRAM+RAM+DISK with both. The disk cache
        # PERSISTS across restarts by default (index restore at init + shutdown
        # flush; invalidated only on model/setting change) -- see
        # EXL2_PROMPT_DISK_PERSIST=0 for the old ephemeral wipe. Env overrides:
        # EXL2_PROMPT_DISK_PATH, EXL2_PROMPT_DISK_LIMIT_MB,
        # EXL2_PROMPT_RAM_LIMIT_MB; kill switches EXL2_PROMPT_DISK=0 (disk only) /
        # EXL2_PROMPT_OFFLOAD=0 (both).
        ram_cap_mb = int(os.environ.get(
            "EXL2_PROMPT_RAM_LIMIT_MB", str(prompt_cache_ram_limit_mb)))
        disk_path = os.environ.get(
            "EXL2_PROMPT_DISK_PATH", prompt_cache_disk_path or "")
        disk_cap_mb = int(os.environ.get(
            "EXL2_PROMPT_DISK_LIMIT_MB", str(prompt_cache_disk_limit_mb)))
        ram_on = bool(prompt_cache_offload) and ram_cap_mb > 0
        disk_on = (bool(disk_path) and disk_cap_mb > 0
                   and os.environ.get("EXL2_PROMPT_DISK", "1") != "0")
        # Second-generation split store (opt-in): lookup metadata on SSD/NVMe,
        # K/V payloads on a separate high-bandwidth low-IOPS volume (RAID0 HDD),
        # NO RAM tier. Enabling it DISABLES the first system entirely (RAM
        # offload + single-path disk tier). Env overrides:
        # EXL2_PROMPT_V2_META_PATH / EXL2_PROMPT_V2_DATA_PATH /
        # EXL2_PROMPT_V2_LIMIT_MB; kill switch EXL2_PROMPT_V2=0.
        v2_meta = os.environ.get(
            "EXL2_PROMPT_V2_META_PATH", prompt_cache_v2_metadata_path or "")
        v2_data = os.environ.get(
            "EXL2_PROMPT_V2_DATA_PATH", prompt_cache_v2_data_path or "")
        v2_cap_mb = int(os.environ.get(
            "EXL2_PROMPT_V2_LIMIT_MB", str(prompt_cache_v2_limit_mb)))
        v2_on = (bool(v2_meta) and bool(v2_data) and v2_cap_mb > 0
                 and os.environ.get("EXL2_PROMPT_V2", "1") != "0")
        if v2_on:
            ram_on = False
            disk_on = False
        self.offload_enabled = (
            (ram_on or disk_on or v2_on)
            and self.mp
            and mtp_drafter is not None
            and os.environ.get("EXL2_PROMPT_OFFLOAD", "1") != "0"
        )
        _model_key = ""
        if self.mp:
            _cfg = getattr(tp_group.model, "config", None)
            _model_key = str(getattr(_cfg, "name", "") or "")
        # Persistent disk tier (default): lineages survive server restarts and
        # are flushed to disk at shutdown; invalidated ONLY by a model change or
        # a setting change captured in the cache fingerprint.
        # EXL2_PROMPT_DISK_PERSIST=0 restores the old ephemeral wipe-at-init.
        _persist = os.environ.get("EXL2_PROMPT_DISK_PERSIST", "1") != "0"
        _fp = _cache_fingerprint(tp_group, mtp_drafter) if self.mp else ""
        self._cold_store = None
        if self.offload_enabled and v2_on:
            self._cold_store = _SplitPromptStore(
                tp_group, v2_meta, v2_data, v2_cap_mb,
                model_key=_model_key, fingerprint=_fp)
            if self._cold_store.disk_dir is None:
                # Init failed (unusable path) -- failure-soft: no cold store.
                self._cold_store = None
                self.offload_enabled = False
        elif self.offload_enabled:
            self._cold_store = _ColdPromptStore(
                tp_group, ram_cap_mb if ram_on else 0,
                disk_path if disk_on else None,
                disk_cap_mb if disk_on else 0,
                model_key=_model_key, persist=_persist, fingerprint=_fp)
        if self.offload_enabled:
            if v2_on:
                xlogger.info(
                    f"MP MTP prompt-cache V2 split store: enabled (metadata SSD "
                    f"{v2_meta}, data {v2_data}, cap {v2_cap_mb} MB, max_batch "
                    f"{self.max_batch}); NO RAM tier; first system (RAM offload "
                    f"+ disk tier) disabled; PERSISTS across restarts/reboots "
                    f"(invalidated on model/setting change)"
                )
            else:
                _tiers = []
                if ram_on:
                    _tiers.append(f"RAM cap {ram_cap_mb} MB")
                if disk_on:
                    _tiers.append(f"DISK cap {disk_cap_mb} MB at {disk_path}")
                xlogger.info(
                    f"MP MTP prompt-cache cold tier: enabled ({', '.join(_tiers)}, "
                    f"max_batch {self.max_batch}; disk cache "
                    f"{'PERSISTS across restarts (invalidated on model/setting change)' if _persist else 'resets on restart/model change'})"
                )
        elif v2_on:
            xlogger.warning(
                "prompt_cache_v2_* requires the mp tensor-parallel backend with "
                "MTP drafting; split store ignored"
            )

        # Shim for container access patterns (generator.generator.*)
        self.generator = self
        self.max_batch_size = self.max_batch
        self.current_loras = []
        self.speculative_ngram = False

        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._prefilling_job = None
        # Active vision jobs' indexed embeddings (id(job) -> job). The union is
        # published on every rank's model so all prefill paths inject image soft
        # tokens; synced on the scheduler thread at admission / finish.
        self._mm_active = {}
        # Scalar-path busy slot read by _busy_count() on the FIRST admission check,
        # before any job has run (_run_job sets it). Must exist from construction.
        self._current_job = None
        # Admission reservations (HTTP 429 gate): request_id -> (deadline, count).
        # Bridges the endpoint's capacity check and the job's enqueue; consumed in
        # enqueue(), TTL-reaped if the request dies before enqueueing. Event-loop
        # thread only. _scalar_progress = (new_tokens, max_new_tokens, gen_start)
        # for the Retry-After estimate on the single-job path.
        self._admission_reservations = {}
        self._scalar_progress = None
        # BeaverNet-only concurrency cap (beavernet.max_inflight): agent-routed
        # requests get their own inflight budget AND may only use batch capacity
        # beyond a local reserve, so public BeaverNet traffic can never starve
        # local slots (the "beavernet rate limits applying to me" 429). 0 = off
        # (BeaverNet shares the generic gate exactly as before).
        self._bn_max_inflight = max(0, int(bn_max_inflight))
        # BeaverNet may occupy at most this many slots -- min(max_inflight,
        # max_batch-1) so at least one slot is ALWAYS free for local traffic.
        # (With max_batch==1 this is 0: BeaverNet cannot share a single slot, so
        # use max_batch_size>=2 to serve BeaverNet alongside local requests.)
        self._bn_cap = (min(self._bn_max_inflight, self.max_batch - 1)
                        if self._bn_max_inflight > 0 else 0)
        self._bn_reservations = {}
        if self.max_batch > 1:
            import queue as _thread_queue
            self._bq = _thread_queue.Queue()
            self._batch_slots = [_Slot() for _ in range(self.max_batch)]
            self._worker = asyncio.create_task(self._run_batch())
        else:
            self._worker = asyncio.create_task(self._run())
        self._closed = False

    def set_loras(self, loras: list):
        if self.mp:
            if loras:
                raise ValueError(
                    "MP LoRAs load via load_loras_mp (per-rank pipe protocol)")
            self.unload_loras_mp()
            return
        self.current_loras = loras
        self._lora_gen = getattr(self, "_lora_gen", 0) + 1
        self._clear_prompt_cache_for_lora_change()

    def load_loras_mp(self, specs: list):
        """Load adapters on EVERY rank (theplan.md §13). specs: [(name, dir, scaling)].
        The returned ids route per-request (OAI model field -> lora_id_for(name))."""
        assert self.mp, "load_loras_mp requires the MP backend"
        self.unload_loras_mp()
        self._lora_ids = {}
        for name, directory, scaling in specs:
            lid = self.tp_group.load_lora(str(directory), float(scaling))
            self._lora_ids[name] = lid
            xlogger.info(f"MP LoRA loaded on all ranks: {name} (id {lid})")
        self.current_loras = list(getattr(self.tp_group, "_loras", []))
        self._clear_prompt_cache_for_lora_change()

    def unload_loras_mp(self):
        if self.mp and getattr(self.tp_group, "_loras", []):
            self.tp_group.unload_loras()
        self._lora_ids = {}
        self.current_loras = []
        self._clear_prompt_cache_for_lora_change()

    def lora_id_for(self, name) -> int:
        """Adapter id for a request's model name; 0 (base) when unknown."""
        return getattr(self, "_lora_ids", {}).get(name, 0)

    def combined_lora_id(self) -> int:
        """Combine-mode identity (default): all loaded adapters apply to every
        job at their own scaling. Negative generation id so a stack change
        invalidates cached lineages; 0 when no adapters are loaded."""
        if self.mp:
            return self.tp_group.combined_lora_id()
        if not self.current_loras:
            return 0
        return -getattr(self, "_lora_gen", 1)

    def _clear_prompt_cache_for_lora_change(self):
        """A LoRA add/remove/reload changes the effective weights, so every cached
        prompt lineage is stale. The generation identity already forces VRAM hot
        rows to re-prefill on mismatch; additionally PURGE the cold store (RAM +
        disk tiers, incl. the V2 split store's meta+data) so stale disk bundles
        don't linger across a stack change (user order 2026-12-28). Safe for
        active jobs: only idle offloaded lineages live in the cold store."""
        cs = getattr(self, "_cold_store", None)
        if cs is None:
            return
        try:
            cs.clear()
            xlogger.info(
                "[prompt-offload] LoRA stack changed -- cold prompt cache "
                "(RAM + disk) cleared")
        except Exception as e:
            xlogger.warning(f"[prompt-offload] LoRA cold-cache clear failed: {e}")

    def enqueue(self, job: "ExLlamaV2ForkJobAsync"):
        # Reject jobs once close() has started (upstream exllamav3 #712). A job
        # enqueued after stop_scheduler() drained the queue and joined the worker
        # would sit in the queue with no scheduler to service it -> its consumer
        # hangs in __aiter__. try_reserve() already 429s new requests when closed;
        # this closes the reserve->enqueue TOCTOU window (reserve passes, close()
        # completes, then enqueue). The endpoint's exception path releases the
        # admission reservation and returns an error instead of hanging.
        if self._closed:
            raise RuntimeError("Generator is closed")
        # Consume the request's admission reservation (n>1 requests reserve one
        # slot per choice; identifiers are "<request_id>-<idx>" there).
        if job.identifier is not None:
            base = str(job.identifier).rsplit("-", 1)[0]
            rec = self._admission_reservations.get(base)
            if rec is not None:
                if rec[1] <= 1:
                    self._admission_reservations.pop(base, None)
                else:
                    self._admission_reservations[base] = (rec[0], rec[1] - 1)
            brec = self._bn_reservations.get(base)
            if brec is not None:
                if brec[1] <= 1:
                    self._bn_reservations.pop(base, None)
                else:
                    self._bn_reservations[base] = (brec[0], brec[1] - 1)
        if self.max_batch > 1:
            self._bq.put_nowait(job)
        else:
            self._queue.put_nowait(job)

    # ---- multimodal (vision) indexed-embedding registry ----

    def _mm_sync(self):
        """Publish the union of active vision jobs' embeddings on every rank. The
        allocator gives each embedding a globally-unique id range, so a combined
        list scatters correctly per position regardless of which job is prefilling.
        Scheduler thread only (pipe calls)."""
        if not self.mp:
            return
        # Dedup by first_index: a cached image embedding is shared across jobs.
        seen, union = set(), []
        for j in self._mm_active.values():
            for e in j.embeddings:
                if e.first_index not in seen:
                    seen.add(e.first_index)
                    union.append(e)
        self.tp_group.set_mm_embeddings(union or None)

    def _mm_add(self, job):
        if getattr(job, "embeddings", None) and id(job) not in self._mm_active:
            self._mm_active[id(job)] = job
            self._mm_sync()

    def _mm_remove(self, job):
        if id(job) in self._mm_active:
            del self._mm_active[id(job)]
            self._mm_sync()

    # ---- admission control: 429 + Retry-After when the batch is full ----

    def _purge_reservations(self):
        now = time.monotonic()
        self._admission_reservations = {
            k: v for k, v in self._admission_reservations.items() if v[0] > now
        }
        self._bn_reservations = {
            k: v for k, v in self._bn_reservations.items() if v[0] > now
        }

    def _busy_count(self):
        if self.max_batch > 1:
            busy = sum(1 for s in self._batch_slots
                       if s.active or s.job is not None)
            busy += self._bq.qsize()
        else:
            job = self._current_job
            # _finished is set BEFORE the eos result is queued: a client that
            # sends its next turn right after [DONE] must not see a busy slot
            # while the worker thread is still recording cache state.
            busy = (1 if job is not None
                    and not getattr(job, "_finished", False) else 0)
            busy += self._queue.qsize()
        return busy

    def _bn_busy_count(self):
        """Busy + queued BeaverNet jobs (job.is_beavernet), for the BeaverNet-only
        inflight cap. Scans active slots / the scalar job and the pending queue."""
        n = 0
        if self.max_batch > 1:
            for s in self._batch_slots:
                j = s.job
                if j is not None and getattr(j, "is_beavernet", False):
                    n += 1
            with self._bq.mutex:
                n += sum(1 for j in list(self._bq.queue)
                         if getattr(j, "is_beavernet", False))
        else:
            j = self._current_job
            if (j is not None and not getattr(j, "_finished", False)
                    and getattr(j, "is_beavernet", False)):
                n += 1
            with self._queue.mutex:
                n += sum(1 for j in list(self._queue.queue)
                         if getattr(j, "is_beavernet", False))
        return n

    def try_reserve(self, request_id, count: int = 1, is_beavernet: bool = False) -> bool:
        """Reserve capacity before generation starts. False when the batch is
        full -- the endpoint answers 429 + Retry-After immediately instead of
        queueing the request behind a full batch.

        BeaverNet-routed requests (is_beavernet) are additionally capped at
        beavernet.max_inflight concurrent AND may only use capacity beyond the
        local reserve, so public BeaverNet traffic never starves local slots.
        Local requests use the full batch capacity, unaffected by the BeaverNet
        cap."""
        self._purge_reservations()
        if self._closed:
            return False
        pending = sum(v[1] for v in self._admission_reservations.values())
        total = self._busy_count() + pending
        if is_beavernet and self._bn_max_inflight > 0:
            bn_pending = sum(v[1] for v in self._bn_reservations.values())
            if self._bn_busy_count() + bn_pending + count > self._bn_cap:
                return False
            if total + count > self.max_batch:
                return False
            self._bn_reservations[request_id] = (time.monotonic() + 30.0, count)
        elif total + count > self.max_batch:
            return False
        self._admission_reservations[request_id] = (time.monotonic() + 30.0, count)
        return True

    def release_reservation(self, request_id):
        self._admission_reservations.pop(request_id, None)
        self._bn_reservations.pop(request_id, None)

    def retry_after_seconds(self) -> int:
        """Estimate when the first slot frees: soonest remaining generation among
        busy rows at its observed rate; 10 s when nothing is measurable yet."""
        best = None
        now = time.perf_counter()
        if self.max_batch > 1:
            for s in self._batch_slots:
                st, job = s.state, s.job
                if not s.active or st is None or job is None:
                    continue
                remaining = max(0, job.max_new_tokens - st.new_tokens)
                elapsed = now - st.time_gen_start
                if st.new_tokens >= 8 and elapsed > 0.25:
                    est = remaining / (st.new_tokens / elapsed)
                    best = est if best is None else min(best, est)
        prog = self._scalar_progress
        if prog is not None:
            n, cap, t0 = prog
            elapsed = now - t0
            if n >= 8 and elapsed > 0.25:
                est = max(0, cap - n) / (n / elapsed)
                best = est if best is None else min(best, est)
        if best is None:
            return 10
        return max(1, min(300, math.ceil(best)))

    async def _run(self):
        while True:
            job = await self._queue.get()
            if job is None:
                break
            if not job.cancelled:
                try:
                    await asyncio.to_thread(self._run_job, job)
                except Exception as e:
                    await job.put_result(e)
            self._queue.task_done()

    async def _run_batch(self):
        try:
            await asyncio.to_thread(self._batch_scheduler)
        except Exception as e:
            import traceback
            xlogger.error(f"Fork batch scheduler crashed: {e}\n{traceback.format_exc()}")
            # Surface the failure to every live job instead of hanging their streams.
            for slot in self._batch_slots:
                if slot.job is not None and not slot.job.cancelled:
                    slot.job.queue.put_nowait(e)
            raise

    async def close(self):
        if self._closed:
            return
        self._closed = True
        await self.stop_scheduler()

        # Free the cold store's worker-local KV storage + detached ring snapshots.
        # MUST run AFTER the scheduler task has joined: release() does drop-cold-bundle
        # send/recv round-trips on the WORKER pipes, and the batch scheduler thread
        # uses those same pipes for its rounds. Running it first (the old order)
        # put two threads on one Connection concurrently during generator recreation
        # -> the length-prefixed pickle stream desynced -> "invalid load key, '\x00'"
        # crashed both the scheduler and close() (debug10.txt). With the worker joined
        # this is the only thread touching the pipes. Best-effort: worker exit releases
        # everything anyway. Persistent disk-tier FILES are kept for the next session.
        if self._cold_store is not None:
            try:
                self._cold_store.release(keep_disk=True)
            except Exception:
                pass

    async def stop_scheduler(self):
        """Abort running jobs, drain the queue and join the scheduler task.
        Idempotent; after it returns no other thread touches the worker pipes,
        so offload/flush pipe round-trips are safe from a single caller."""
        if getattr(self, "_scheduler_stopped", False):
            return
        self._scheduler_stopped = True
        self._admission_reservations.clear()

        # Abort the running job, cancel anything still queued
        job = getattr(self, "_current_job", None)
        if job is not None:
            self._signal_abort(job)
        if self.max_batch > 1:
            for slot in self._batch_slots:
                if slot.job is not None:
                    self._signal_abort(slot.job)
            while not self._bq.empty():
                try:
                    queued = self._bq.get_nowait()
                except Exception:
                    break
                if queued is not None and not queued.cancelled:
                    await queued.cancel()
            self._bq.put(None)
        else:
            while not self._queue.empty():
                queued = self._queue.get_nowait()
                if queued is not None and not queued.cancelled:
                    await queued.cancel()
                self._queue.task_done()
            await self._queue.put(None)
        try:
            await self._worker
        except asyncio.CancelledError:
            pass

    async def flush_prompt_cache_to_disk(self):
        """SHUTDOWN flush (user order 2026-12-10): save the ENTIRE live prompt
        cache to the disk tier so it survives the restart — every valid VRAM row
        (batch slots or the scalar lineage) is packed straight to disk, then all
        RAM-tier lineages are tiered down. The disk cap is respected: when it
        fills, the remaining (coldest) lineages are dropped. Must run while the
        MP workers are still alive and BEFORE tp_group.close(); the scheduler is
        stopped first so this is the only thread on the worker pipes."""
        cs = self._cold_store
        if cs is None or not cs.disk_dir:
            return
        await self.stop_scheduler()
        await asyncio.to_thread(self._flush_prompt_cache_sync)

    def _flush_prompt_cache_sync(self):
        cs = self._cold_store
        pg = self.tp_group
        min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
        saved = 0

        def _save_row(r, ids, pos, wb, prompt_boundary, salt):
            nonlocal saved
            try:
                if ids is None or pos < min_len:
                    return
                bundle = pg.offload_row(r, pos=pos, wb=wb,
                                        prompt_boundary=prompt_boundary)
                if bundle is None:
                    return
                bundle["salt"] = salt or ""
                rec = cs.put(bundle, ids, pos, wb, prompt_boundary, force_disk=True)
                if rec is not None:
                    saved += 1
            except Exception as e:
                xlogger.warning(
                    f"[prompt-disk] shutdown save row {r} failed "
                    f"({type(e).__name__}: {e}); lineage dropped"
                )

        try:
            if self.max_batch > 1:
                for r, slot in enumerate(self._batch_slots):
                    if not slot.cache_valid or slot.cached_ids is None:
                        continue
                    pos = int(pg.cache.seq_lens[r])
                    if pos != slot.cached_pos:
                        continue
                    _save_row(r, slot.cached_ids, pos, int(pg.cache.window_begs[r]),
                              slot.prompt_boundary, slot.cached_salt)
            elif self._cache_valid and self._cached_ids is not None:
                if getattr(pg.cache, "paged", False):
                    pos, wb = int(pg.cache.seq_lens[0]), int(pg.cache.window_begs[0])
                else:
                    pos, wb = int(pg.cache.current_seq_len), int(pg.cache.window_beg)
                if pos == self._cached_pos:
                    _save_row(0, self._cached_ids, pos, wb,
                              self._prompt_boundary, self._cached_salt)
            cs.tier_all_to_disk()
            xlogger.info(
                f"[prompt-disk] shutdown flush complete: {saved} live VRAM "
                f"lineages saved; DISK "
                f"{cs.disk_total / 2**20:.0f}/{cs.disk_cap / 2**20:.0f} MB, "
                f"{sum(1 for r in cs.entries.values() if r['tier'] == 'disk')} "
                f"lineages persist for the next start"
            )
        except Exception as e:
            xlogger.warning(
                f"[prompt-disk] shutdown flush failed ({type(e).__name__}: {e})"
            )

    def _vram_watch(self, tag):
        """Opt-in (EXL2_VRAM_WATCH=1) VRAM accounting: device-wide usage per GPU,
        per-rank allocator allocated/reserved (leak vs fragmentation), graph/FI
        wrapper counts and cold-store size. Localizes steady VRAM growth."""
        if os.environ.get("EXL2_VRAM_WATCH", "0") != "1":
            return
        try:
            pg = self.tp_group
            nd = torch.cuda.device_count()
            used = []
            for d in range(nd):
                f, t = torch.cuda.mem_get_info(d)
                used.append((t - f) / 2**20)
            lines = [f"[vram-watch] {tag} dev_used_MiB="
                     + ",".join(f"{u:.0f}" for u in used)]
            ma = [torch.cuda.memory_allocated(d) / 2**20 for d in range(nd)]
            mr = [torch.cuda.memory_reserved(d) / 2**20 for d in range(nd)]
            lines.append("[vram-watch]   master alloc/reserved MiB="
                         + ",".join(f"{a:.0f}/{r:.0f}" for a, r in zip(ma, mr)))
            for dev, w in sorted(pg.workers.items()):
                w.send("exec", (_worker_vram_stats, ()))
            for dev, w in sorted(pg.workers.items()):
                a, r, ng, fi = w.recv()
                lines.append(f"[vram-watch]   rank{dev} alloc/reserved MiB={a:.0f}/{r:.0f} "
                             f"graphs={ng} fi(d/p/r)={fi[0]}/{fi[1]}/{fi[2]}")
            model = getattr(pg, "model", None)
            tg = getattr(model, "tp_graph", None)
            ctx = getattr(model, "tp_context", None)
            if tg is not None:
                lines.append(f"[vram-watch]   master graphs={list(tg.runners.keys())}")
            if ctx is not None:
                lines.append(f"[vram-watch]   master fi(d/p/r)="
                             f"{len(ctx.fi_decode)}/{len(ctx.fi_prefill)}/{len(ctx.fi_decode_rows)}")
            d = self.mtp_drafter
            if d is not None:
                sp = getattr(d, "sparse", None)
                spn = None if sp is None or sp.subset is None else sp.subset.shape[0]
                # Multi-batch drafting uses the per-B batch graphs (_b_graphs); the
                # scalar _draft_graph is only set on the B=1 eager-fallback path, so
                # report a draft graph active if EITHER is captured.
                _bg = getattr(d, '_b_graphs', {})
                _dg = d._draft_graph is not None or any(
                    ent.get("graph") is not None for ent in _bg.values())
                lines.append(f"[vram-watch]   draft graph={_dg} "
                             f"b_graphs={list(_bg.keys())} "
                             f"sparse_cols={spn}")
            if self._cold_store is not None:
                _cs = self._cold_store
                lines.append(f"[vram-watch]   cold store="
                             f"RAM {_cs.total / 2**20:.0f}/{_cs.cap / 2**20:.0f} MB, "
                             f"DISK {_cs.disk_total / 2**20:.0f}/"
                             f"{_cs.disk_cap / 2**20:.0f} MB / "
                             f"{len(_cs.entries)} entries")
            if os.environ.get("EXL2_VRAM_CENSUS", "0") == "1":
                tot, rows, flat = _tensor_census(0, top = 24)
                lines.append(f"[census] master dev0 live={tot / 2**20:.0f} MiB "
                             f"(allocator {torch.cuda.memory_allocated(0) / 2**20:.0f}) "
                             f"storages={len(flat)}")
                for dt, nb, cnt, shp in rows:
                    lines.append(f"[census]   {dt} {nb / 2**20:.1f} MiB x{cnt} "
                                 f"= {cnt * nb / 2**20:.0f} MiB shape={shp}")
                prev = _CENSUS_PREV.get("master")
                if prev is not None:
                    deltas = []
                    for k, (cnt, agg, shp) in flat.items():
                        pc, pa, _ = prev.get(k, (0, 0, None))
                        if cnt != pc or agg != pa:
                            deltas.append((agg - pa, k[0], k[1], cnt - pc, cnt, shp))
                    deltas.sort(key = lambda d: -abs(d[0]))
                    for dagg, dt, nb, dcnt, cnt, shp in deltas[:14]:
                        lines.append(f"[census-delta] {dt} {nb / 2**20:.2f} MiB "
                                     f"d_count={dcnt:+d} now_x{cnt} "
                                     f"d_MiB={dagg / 2**20:+.1f} shape={shp}")
                    if os.environ.get("EXL2_VRAM_REFS", "0") == "1":
                        big = [d[5] for d in deltas
                               if d[0] > 0 and len(d[5]) == 2 and d[5][0] > 32][:6]
                        for shp, chain in _census_refs(0, big).items():
                            lines.append(f"[census-refs] shape={shp} {chain}")
                _CENSUS_PREV["master"] = flat
                for dev, w in sorted(pg.workers.items()):
                    w.send("exec", (_worker_tensor_census, ()))
                for dev, w in sorted(pg.workers.items()):
                    wt, wrows, wflat = w.recv()
                    lines.append(f"[census] rank{dev} live={wt / 2**20:.0f} MiB "
                                 f"storages={len(wflat)}")
                    wp = _CENSUS_PREV.get(dev)
                    if wp is not None:
                        wd = []
                        for k, (cnt, agg, shp) in wflat.items():
                            pc, pa, _ = wp.get(k, (0, 0, None))
                            if cnt != pc or agg != pa:
                                wd.append((agg - pa, k[0], k[1], cnt - pc, cnt, shp))
                        wd.sort(key = lambda d: -abs(d[0]))
                        for dagg, dt, nb, dcnt, cnt, shp in wd[:8]:
                            lines.append(f"[census-delta] rank{dev} {dt} "
                                         f"{nb / 2**20:.2f} MiB d_count={dcnt:+d} "
                                         f"now_x{cnt} d_MiB={dagg / 2**20:+.1f} shape={shp}")
                    _CENSUS_PREV[dev] = wflat
            xlogger.info("\n".join(lines))
        except Exception as e:
            xlogger.warning(f"[vram-watch] failed: {type(e).__name__}: {e}")

    # ------------------------------------------------------------------ job execution

    def _put(self, job, result):
        if not job.cancelled:
            self._loop.call_soon_threadsafe(job.queue.put_nowait, result)

    def _signal_abort(self, job):
        """Set BOTH abort signals: the job-level event (checked per emitted token) and
        the MP prefill flag (checked per prefill chunk on every rank). Without the
        latter, a disconnected 80k prompt keeps prefilling for minutes after the
        request is gone -- the token loop never runs until prefill finishes.

        Multi-batch: the prefill flag is GLOBAL (one collective abort per chunk), so it
        is set only for the job currently prefilling. Other jobs' aborts are handled at
        the next round boundary via their job-level event -- setting the global flag
        for them would kill an unrelated job's in-flight prefill."""
        job.abort_event.set()
        pg = getattr(self, "tp_group", None)
        af = getattr(pg, "abort_flag", None)
        if af is not None:
            if self.max_batch <= 1 or getattr(self, "_prefilling_job", None) is job:
                af.set()

    def _run_job(self, job):
        self._current_job = job
        try:
            if self.mp and self.mtp_drafter is not None and self._mp_mtp_eligible(job):
                self._run_job_mp_mtp(job)
            else:
                self._run_job_streaming(job)
        finally:
            self._current_job = None
            self._scalar_progress = None

    def _mp_mtp_eligible(self, job) -> bool:
        # BUG 104: MP MTP now supports sampling (exact-resync from the target's verified
        # logits, mirroring SP), so non-greedy requests no longer fall back to plain MP.
        #
        # BUG 109: MP MTP also supports grammar/schema FILTERS. The batch driver applies
        # them as a logit mask inside its acceptance walk and feeds each accepted token
        # back into the filter state (filtered rows take the serial walk, since the
        # allowed set at draft k depends on which drafts were accepted).
        #
        # Routing filtered jobs to the plain MP path was actively harmful, not merely
        # slow: with kv_cache_int8 + sparse_draft_head the plain solo path does not
        # maintain the state the quantized-KV / sparse-head decode depends on, and the
        # scheduler could wedge (GPU idle, CPU pinned) until the client cancelled. Any
        # job that still cannot be served by MTP is rejected at admission instead of
        # silently falling back.
        if job.banned_strings:
            xlogger.warning(
                "banned_strings are not supported by MP MTP; using plain MP decoding "
                "for this request"
            )
            return False
        return True

    def _fresh_cache(self, cache):
        """
        Force a full prefill per job. Cross-job K/V reuse would rewind the SWA
        ring's window_beg bookkeeping, which is not rewind-safe on these paths.
        """

        cache.current_seq_len = 0
        if hasattr(cache, "window_beg"):
            cache.window_beg = 0

    def _run_job_streaming(self, job, streaming=None, row=None):
        g = streaming if streaming is not None else self.streaming
        settings = job.gen_settings

        g.speculative_ngram = self.speculative_ngram and self.mtp_drafter is None
        g.sequence_ids = None
        if row is not None:
            # Batch-mode plain solo run: reset ONLY this slot's row (other slots keep
            # their live K/V). The plain path does not maintain the append-only
            # snapshot, so the slot's lineage is invalidated (tiered to RAM first
            # when offload is enabled, so an MTP continuation can still restore it).
            self._offload_slot(self._batch_slots[row], row)
            self.tp_group.mtp_reset_row(row)
            self._batch_slots[row].cache_valid = False
            # Plain solo run: adopt the job's adapter identity after the reset (§13).
            self.tp_group.set_row_lora(row, getattr(job, "lora_id", 0))
            self._batch_slots[row].cached_lora = getattr(job, "lora_id", 0)
            self._batch_slots[row].cached_salt = getattr(job, "cache_salt", "") or ""
            depth = self._job_depth(job)
            cap = max(0, depth - job.input_ids.shape[-1] - 1)
            if job.max_new_tokens > cap:
                job.max_new_tokens = cap
        elif self.mp:
            # Full distributed reset (current_seq_len + window_beg on every rank,
            # plus stale MTP gather buffers) -- invalidates the MP MTP prompt cache
            self._offload_scalar_lineage()
            self.tp_group.mtp_reset_cache()
            self._cache_valid = False
            self.tp_group.set_row_lora(0, getattr(job, "lora_id", 0))
            self._cached_lora = getattr(job, "lora_id", 0)
            self._cached_salt = getattr(job, "cache_salt", "") or ""
            depth = self._job_depth(job)
            cap = max(0, depth - job.input_ids.shape[-1] - 1)
            if job.max_new_tokens > cap:
                job.max_new_tokens = cap
        else:
            self._fresh_cache(g.cache)

        stop_tokens = {t for t in job.stop_conditions if isinstance(t, int)}
        stop_strings = [t for t in job.stop_conditions if isinstance(t, str)]

        time_start = time.perf_counter()
        self._prefilling_job = job
        g.begin_stream_ex(
            job.input_ids,
            settings,
            token_healing=job.token_healing,
            loras=self.current_loras or None,
            return_probabilities=job.return_probs,
            return_top_tokens=job.return_top_tokens,
            return_logits=job.return_logits,
            abort_event=job.abort_event,
            decode_special_tokens=job.decode_special_tokens,
            banned_strings=job.banned_strings,
            filters=job.filters,
            filter_prefer_eos=job.filter_prefer_eos,
        )
        self._prefilling_job = None
        time_prefill = time.perf_counter() - time_start

        new_tokens = 0
        full_text = ""
        stop_string = None
        time_gen_start = time.perf_counter()

        while new_tokens < job.max_new_tokens:
            if job.abort_event.is_set():
                break

            ban = list(stop_tokens) if new_tokens < job.min_new_tokens else None
            r = g.stream_ex(ban_tokens=ban)

            chunk = r["chunk"]
            chunk_ids = r["chunk_token_ids"]
            n = chunk_ids.shape[-1] if chunk_ids is not None else 0
            new_tokens += n
            if row is None:
                self._scalar_progress = (new_tokens, job.max_new_tokens, time_gen_start)
            full_text += chunk

            result = {
                "stage": "streaming",
                "identifier": job.identifier,
                "text": chunk,
                "token_ids": chunk_ids,
                "eos": False,
            }
            if job.return_probs and "probs" in r:
                result["token_probs"] = r["probs"]
            if job.return_top_tokens:
                result["top_k_tokens"] = r.get("top_tokens")
                result["top_k_probs"] = r.get("top_probs")
            if job.return_logits and "logits" in r:
                result["logits"] = r["logits"]

            if r["eos"]:
                last_tok = int(g.sequence_ids[0, -1].item())
                if last_tok in stop_tokens:
                    reason = "stop_token"
                else:
                    # The stop string itself is excluded from the emitted text;
                    # look for it in the decoded tail of the full sequence.
                    tail = self.tokenizer.decode(
                        g.sequence_ids[:, -64:], decode_special_tokens=True
                    )[0]
                    matched = next((s for s in stop_strings if s in tail), None)
                    if matched is not None:
                        reason = "stop_string"
                        stop_string = matched
                    elif job.filters:
                        reason = "end_filter"
                    else:
                        reason = "stop_token"
                self._finish(
                    job,
                    reason,
                    new_tokens,
                    full_text,
                    time_start,
                    time_prefill,
                    time_gen_start,
                    stop_token=last_tok if reason == "stop_token" else None,
                    stop_string=stop_string if reason == "stop_string" else None,
                    extra_text=chunk,
                    extra_ids=chunk_ids,
                )
                return

            self._put(job, result)

        self._finish(
            job,
            "max_new_tokens",
            new_tokens,
            full_text,
            time_start,
            time_prefill,
            time_gen_start,
        )

    def _run_job_mp_mtp(self, job):
        try:
            self._run_job_mp_mtp_impl(job)
        except torch.OutOfMemoryError:
            # Self-diagnosing OOM: dump the component VRAM + context state at the
            # failure point so one run localizes the culprit (aux staging, draft
            # KV, graph pools, prefill transients) without a guess-and-check cycle.
            try:
                pg = self.tp_group
                d = self.mtp_drafter
                per = " ".join(
                    f"dev{i}={torch.cuda.memory_allocated(i) / 2**20:.0f}/"
                    f"{torch.cuda.memory_reserved(i) / 2**20:.0f}"
                    for i in range(torch.cuda.device_count()))
                stag = getattr(pg.model, "_dflash_aux_staging", None)
                xlogger.error(
                    f"[dflash-oom] alloc/reserved MiB: {per} | "
                    f"prompt={job.input_ids.shape[-1]} "
                    f"cache_pos={pg.cache.current_seq_len} "
                    f"draft_ctx={getattr(d, 'ctx_len', -1)} "
                    f"draft_gpu={getattr(d, 'footprint', lambda: 0)() / 2**20:.0f} MiB "
                    f"aux_staging={tuple(stag.shape) if stag is not None else None}")
            except Exception:
                pass
            raise
        finally:
            self._record_cache_state(job)

    def _hybrid_trim_overshoot(self, r, clen):
        """Job-end: rewind a hybrid row's committed-but-unemitted bonus KV (and
        its GDN recurrent state) to the emitted frontier while the last verify
        staging is still fresh. A cold-restored / cloned lineage carries no
        staging, so any positive overshoot would be unrewindable later -- the
        reuse gates would reject it and re-prefill. Skips when the row is not in
        the staged window (a later round overwrote it); the gates then reset."""
        pg = self.tp_group
        cache = pg.cache
        cpos = cache.seq_lens[r] if self.max_batch > 1 else cache.current_seq_len
        if not (self._hybrid and 0 < cpos - clen <= self.mtp_window + 1):
            return cpos
        stage = getattr(cache, "gdn_stage", None)
        if not stage:
            return cpos
        st = next(iter(stage.values()), None)
        if st is None:
            return cpos
        rmap = st.get("row_map")
        if rmap is not None:
            if r not in rmap:
                return cpos
            bi = rmap.index(r)
        else:
            bi = 0
        ss = cache.gdn_stage_start
        ss = ss[bi] if isinstance(ss, (list, tuple)) else ss
        n = clen - ss
        if n < 0 or n > cache.gdn_stage_len:
            return cpos
        if self.max_batch > 1:
            pg.mtp_gdn_trim_row(r, clen)
            return cache.seq_lens[r]
        pg.mtp_gdn_trim(clen)
        return cache.current_seq_len

    def _job_depth(self, job):
        """Effective per-sequence context depth for a job: the cache's max_seq_len,
        tightened by the job's BeaverNet separate context limit (max_context_tokens)
        when set. Bounds generation so prompt + new tokens stays within the cap and
        the lineage draws no more than that many tokens of pages from the shared
        unified pool (no extra VRAM). 0 / unset = full cache depth."""
        depth = self.tp_group.cache.max_seq_len
        jcap = getattr(job, "max_context_tokens", 0) or 0
        return min(depth, jcap) if jcap > 0 else depth

    def _reprocess_gate(self, n_prompt, why=None, job=None):
        """Hard full-prefill cap (max_reprocess_tokens, default 0 = off).

        Called on EVERY full-from-scratch prefill branch (brand-new prompts
        included) -- never on partial reuse paths, so conversations may grow
        past the cap through continuations and edits. Raises
        FullReprocessExceededError (-> HTTP 400, code full_reprocess_disabled)
        before the prompt is prefilled.

        A per-job cap (job.max_reprocess_tokens, captured in model.py from
        beavernet.max_reprocess_tokens for BeaverNet-routed requests) wins
        over the global cap; 0 / unset falls back to the global one. Jobs
        run in a worker thread, so the cap must travel on the job itself.
        """
        cap = getattr(job, "max_reprocess_tokens", 0) or self.max_reprocess_tokens
        if cap <= 0 or n_prompt <= cap:
            return
        reason = f" ({why})" if why else ""
        xlogger.info(
            f"MP MTP prompt cache: full prefill of {n_prompt} tok BLOCKED "
            f"(max_reprocess_tokens {cap}){reason}"
        )
        # Scalar path: the job-end _record_cache_state must NOT invalidate the
        # snapshot for a gated job (no prefill ran). The batch path ignores it.
        self._skip_cache_record = True
        raise FullReprocessExceededError(
            f"Full prompt processing above {cap} tokens is disabled "
            f"(max_reprocess_tokens); this request would prefill {n_prompt} "
            f"tokens from scratch{reason}. Conversations may grow past the "
            f"limit through continuations and partial re-use (edits to recent "
            f"history included): start with a prompt under {cap} tokens and "
            f"extend it, or keep full prompts under the limit."
        )

    def _record_cache_state(self, job):
        """Snapshot (prompt + every emitted token) and the live cache position.

        The cache position can differ from the snapshot length by a SMALL amount:
        at rest it is len-1 (the last round's bonus is emitted but K/V-committed
        by the next verify); a mid-round stop leaves up to W extra committed draft
        tokens past the emitted prefix. Both are reusable -- see the geometric
        check in _run_job_mp_mtp_impl. Large deviations (aborted prefill) fail the
        prefix/overshoot checks there and fall back to a full re-prefill.
        """
        pg = self.tp_group
        ids = getattr(self, "_job_prompt_ids", None)
        all_ids = getattr(self, "_job_all_ids", None)
        self._job_prompt_ids = None
        self._job_all_ids = None
        if getattr(self, "_skip_cache_record", False):
            # Reprocess-gated job: raised before prefill, so keep the existing
            # snapshot/KV state untouched (a corrected retry must still reuse it).
            # Gate paths that already reset the cache invalidate it themselves.
            self._skip_cache_record = False
            return
        if ids is None or all_ids is None or pg is None:
            self._cache_valid = False
            return
        if all_ids:
            full = torch.cat([ids, torch.tensor([all_ids], dtype=torch.long)], dim=-1)
        else:
            full = ids
        self._cached_ids = full.contiguous()
        self._cached_pos = self._hybrid_trim_overshoot(0, full.shape[-1])
        self._cache_valid = True
        self._cached_lora = getattr(job, "lora_id", 0)
        self._cached_salt = getattr(job, "cache_salt", "") or ""

    def _mtp_seed_floor(self, row):
        """Lowest readable EAGLE hidden-history position on a row (0 = no
        constraint). A cold import carries only the tail + boundary frontier
        hiddens; an append prefill seeding below this floor must fall back to a
        full re-prefill instead of asserting in the drafter."""
        d = getattr(self, "mtp_drafter", None)
        inner = getattr(d, "d", None) or getattr(d, "drafter", None) or d
        vf = getattr(inner, "_hist_valid_from", None)
        try:
            return int(vf[row]) if vf is not None else 0
        except (IndexError, TypeError):
            return 0

    def _offload_scalar_lineage(self):
        """Tier the sequential path's idle lineage (row 0) to RAM before it is
        discarded (opt-in). Failure-soft: any error skips the offload; the reset /
        re-prefill proceeds exactly as without the feature. Never allocates VRAM."""
        if not self.offload_enabled or not self._cache_valid or self._cached_ids is None:
            return
        pg = self.tp_group
        if getattr(pg.cache, "paged", False):
            # Paged pool: current_seq_len/window_beg are not maintained by
            # grow(); the per-row lists are authoritative.
            pos, wb = pg.cache.seq_lens[0], pg.cache.window_begs[0]
        else:
            pos, wb = pg.cache.current_seq_len, pg.cache.window_beg
        min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
        if pos < min_len or pos != self._cached_pos:
            if os.environ.get("EXL2_PCACHE_DBG", "0") == "1":
                xlogger.info(f"[pcache-dbg] scalar save skipped: pos={pos} "
                             f"cached_pos={self._cached_pos} min_len={min_len}")
            return
        # Pre-pack dedup (mirrors the batch path): skip the D2H pack when this exact
        # lineage is already cold-stored.
        _meta = pg.ring_snapshot_meta(0)
        _snap_wb = _meta[1] if _meta is not None else None
        _dup = self._cold_store.find_identical(
            self._cached_ids, pos, wb, self._prompt_boundary,
            self._cached_lora, self._cached_salt, _snap_wb)
        if _dup is not None:
            self._cold_store.touch(_dup)
            if os.environ.get("EXL2_PCACHE_DBG", "0") == "1":
                xlogger.info(f"[pcache-dbg] scalar save skipped: identical cold "
                             f"lineage already stored ({pos} tok)")
            return
        try:
            if not self._cold_store.make_room(_estimate_offload_bytes(pg, 0, pos, wb)):
                if os.environ.get("EXL2_PCACHE_DBG", "0") == "1":
                    xlogger.info(f"[pcache-dbg] scalar save skipped: make_room "
                                 f"refused (pos={pos})")
                return
            bundle = pg.offload_row(0, pos=pos, wb=wb,
                                    prompt_boundary=self._prompt_boundary)
            if bundle is None:
                return
            bundle["salt"] = self._cached_salt
            rec = self._cold_store.put(bundle, self._cached_ids, pos, wb,
                                       self._prompt_boundary)
            if rec is not None:
                xlogger.info(
                    f"[prompt-offload] lineage -> {rec['tier'].upper()} ({pos} tok, "
                    f"{bundle['bytes'] / 2**20:.0f} MB); store "
                    f"RAM {self._cold_store.total / 2**20:.0f}/"
                    f"{self._cold_store.cap / 2**20:.0f} MB, "
                    f"DISK {self._cold_store.disk_total / 2**20:.0f}/"
                    f"{self._cold_store.disk_cap / 2**20:.0f} MB, "
                    f"{len(self._cold_store.entries)} entries"
                )
        except Exception as e:
            xlogger.warning(
                f"[prompt-offload] offload failed ({type(e).__name__}: {e}); "
                f"lineage discarded"
            )

    def _run_job_mp_mtp_impl(self, job):
        from exllamav2.mtp_mp import MTPMPDriver

        pg = self.tp_group
        settings = job.gen_settings
        stop_tokens = {t for t in job.stop_conditions if isinstance(t, int)}
        matcher = _StopStringMatcher(
            [t for t in job.stop_conditions if isinstance(t, str)],
            _ThoughtPhaseGate(settings),
        )

        # Append-only prompt cache: a chat continuation shares the entire previous
        # context as a prefix, so keep the K/V and prefill only the new suffix instead
        # of reprocessing tens of thousands of tokens. The SWA ring's window_beg
        # bookkeeping is not rewind-safe, so reuse is allowed ONLY for a strict
        # extension of the cached sequence; any divergence falls back to full reset.
        ids_cpu = job.input_ids.cpu()
        self._job_prompt_ids = ids_cpu
        n_prompt = ids_cpu.shape[-1]
        self._vram_watch(f"scalar job n={n_prompt}")
        # LoRA identity (§13): the hot lineage only serves the same adapter.
        job_lid = getattr(job, "lora_id", 0)
        job_salt = getattr(job, "cache_salt", "") or ""
        if self._cached_lora != job_lid or self._cached_salt != job_salt:
            # Cross-tenant eviction: tier the previous tenant's lineage BEFORE
            # invalidating it (else _offload_scalar_lineage sees _cache_valid=False
            # and discards it -> the previous tenant's next turn full re-prefills).
            self._offload_scalar_lineage()
            self._cache_valid = False
        cached = self._cached_ids if self._cache_valid else None
        # EXL2_PROMPT_REUSE=0 (opt-in isolation, default ON): force a full reset +
        # re-prefill every turn, bypassing hot reuse / boundary restore / partial /
        # cold restore. A/B tool to pin whether multi-turn degeneration lives in the
        # reuse path (coherent with it OFF => reuse corrupts) vs elsewhere.
        _reuse_off = os.environ.get("EXL2_PROMPT_REUSE", "1") == "0"
        if _reuse_off:
            cached = None
        reuse = False
        why = None
        restored = False
        restore_pos = 0   # the OLD prompt boundary restored to (DFlash aux_p0);
                          # captured here because _prompt_boundary is overwritten
                          # with the new prompt length before begin() below
        prefill_ids = ids_cpu
        cold_partial = False
        start = 0
        if self.offload_enabled and not _reuse_off:
            # Cold-tier lookup: when the hot lineage will neither reuse nor restore,
            # a RAM-resident lineage may match this prompt better. Restore it into
            # row 0 and adopt its metadata so the decision block below runs against
            # it (reuse / boundary restore); a divergent prompt prefills the shared
            # prefix's suffix directly (cold_partial).
            own_ok = False
            if cached is not None:
                clen0 = cached.shape[-1]
                m0 = min(clen0, n_prompt)
                cpos0 = self._cached_pos
                if (torch.equal(ids_cpu[:, :m0], cached[:, :m0]) and m0 == clen0
                        and n_prompt > min(cpos0, clen0)
                        and -(self.mtp_window + 1) <= cpos0 - clen0 <= 8
                        and max(0, clen0 - (getattr(self.tp_group.model.config,
                                                    "sliding_window", 0) or 0))
                        >= pg.cache.window_beg):
                    own_ok = True   # reuse will hit
                elif (self._prompt_boundary > 0 and n_prompt > self._prompt_boundary
                        and self._prompt_boundary <= clen0
                        and torch.equal(ids_cpu[:, :self._prompt_boundary],
                                        cached[:, :self._prompt_boundary])):
                    own_ok = True   # boundary restore may hit
            if not own_ok:
                min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
                sw = getattr(self.tp_group.model.config, "sliding_window", 0) or 0
                cold = self._cold_store.match(ids_cpu, min_len, lora_id=job_lid, salt=job_salt)
                p_own = 0
                if cached is not None:
                    m1 = min(cached.shape[-1], n_prompt)
                    match1 = _prefix_match_len(ids_cpu, cached, m1)
                    p1 = min(match1, self._cached_pos)
                    if match1 >= min_len and p1 > 0 and max(0, p1 - sw) >= pg.cache.window_beg:
                        p_own = p1
                if cold is not None and cold[2] > p_own:
                    rec, match_len, p = cold
                    self._cold_store.touch(rec)
                    self._offload_scalar_lineage()
                    clen = rec["ids"].shape[-1]
                    cpos = rec["pos"]
                    boundary = rec["prompt_boundary"]
                    overshoot = cpos - clen
                    has_snap = rec["snap_wb"] is not None
                    try:
                        t0 = time.perf_counter()
                        self._cold_store.n_restore += 1
                        # Full restore + re-attach the boundary snapshot + adopt, then
                        # decide reuse / boundary-rewind / partial inline (mirrors the
                        # batch path). The snapshot rewinds the ring to the boundary even
                        # after a long generation shifted it past, so a thought-stripped
                        # continuation of a LONG cold chat restores its document.
                        # DISK entries materialize first (parallel per-rank reads).
                        bundle = self._cold_store.materialize(rec)
                        if bundle is None:
                            raise IOError("cold restore: disk read failed")
                        pg.restore_row(0, bundle, cpos, attach_snapshot=True)
                        self._cached_ids = rec["ids"]
                        self._cached_pos = cpos
                        self._prompt_boundary = boundary
                        self._cache_valid = True
                        self._cached_lora = rec.get("lora_id", 0)
                        self._cached_salt = rec.get("salt", "")
                        self._cold_store.consume(rec["id"])
                        cached = self._cached_ids
                        wb = pg.cache.window_beg
                        # Hybrid: the restored recurrent state sits AT cpos with no
                        # verify staging to rewind it -- only a forward continuation
                        # (overshoot <= 0) is valid; trims/partial prefixes reset.
                        if (match_len >= clen and n_prompt >= clen
                                and torch.equal(ids_cpu[:, :clen], rec["ids"][:, :clen])
                                and -(self.mtp_window + 1) <= overshoot <= 8
                                and (not self._hybrid or overshoot <= 0)
                                and clen >= wb):
                            start = min(cpos, clen)
                            if cpos > clen:
                                pg.mtp_set_seq_len(clen)
                            reuse = True
                            kind = "cold restore"
                        elif (has_snap and boundary > 0
                                and (pg.restore_prompt_gdn_row(0, boundary)
                                     if self._hybrid
                                     else pg.restore_prompt_ring(boundary))):
                            wb_now = pg.cache.window_beg
                            target = min(match_len, boundary)
                            if self._hybrid:
                                # GDN snapshot restores the state AT the boundary; the
                                # prompt must share the cached prefix up to it.
                                if target >= boundary:
                                    start = boundary
                                    restored = True
                                    restore_pos = boundary
                                    kind = "cold restore + boundary rewind"
                                else:
                                    pg.mtp_reset_cache()
                                    start = 0
                                    kind = "cold restore (reset)"
                            elif max(0, target - sw) >= wb_now:
                                # Ring covers [wb_now, boundary]; generation at target
                                # needs [target - sw, target] -> full window coverage.
                                if target < boundary:
                                    pg.truncate_cache(target)
                                start = target
                                restored = True
                                restore_pos = boundary
                                kind = "cold restore + boundary rewind"
                            else:
                                pg.mtp_reset_cache()
                                start = 0
                                kind = "cold restore (reset)"
                        elif not self._hybrid and max(0, match_len - sw) >= wb:
                            pg.truncate_cache(match_len)
                            start = match_len
                            kind = "cold restore (partial prefix)"
                        else:
                            pg.mtp_reset_cache()
                            start = 0
                            kind = "cold restore (reset)"
                        if n_prompt <= start:
                            # Exact-match prompt: rewrite the last token. Prefill
                            # APPENDS at current_seq_len, so the cache must sit AT
                            # start (p-1), not p -- truncating to p left it one token
                            # past the prompt -> commit_base "beyond tracked tokens"
                            # (crash.txt CRASH 1). Below the ring origin: full reset.
                            # Hybrid: a one-token rewind needs the verify staging the
                            # restored lineage does not carry -> full reset instead.
                            if self._hybrid:
                                pg.mtp_reset_cache()
                                start = 0
                            else:
                                start -= 1
                                if max(0, start - sw) >= pg.cache.window_beg:
                                    pg.truncate_cache(start)
                                else:
                                    pg.mtp_reset_cache()
                                    start = 0
                        if start > 0 and start - 1 < self._mtp_seed_floor(0):
                            # EAGLE append seed below the imported history floor
                            # (deep truncate / partial prefix): full re-prefill.
                            pg.mtp_reset_cache()
                            start = 0
                            kind = "cold restore (eagle seed unavailable)"
                        if start == 0:
                            # Cold restore degenerated to a FULL re-prefill of a known
                            # lineage; the row was already reset above, so the snapshot
                            # no longer describes live K/V.
                            self._cache_valid = False
                            self._reprocess_gate(n_prompt, kind, job=job)
                        prefill_ids = ids_cpu[:, start:]
                        cold_partial = True   # cold path decided; skip the hot block
                        dt = (time.perf_counter() - t0) * 1000
                        xlogger.info(
                            f"MP MTP prompt cache {kind}: restored {cpos} tok from "
                            f"{rec.get('tier', 'ram').upper()} in {dt:.0f} ms, "
                            f"prefilling {n_prompt - start} new"
                        )
                        if os.environ.get("EXL2_PROMPT_CACHE_DEBUG", "0") == "1":
                            xlogger.info(
                                f"[pcache] cold kind={kind} n={n_prompt} start={start} "
                                f"cpos={cpos} clen={clen} match={match_len} bnd={boundary} "
                                f"seq={pg.cache.current_seq_len} wb={pg.cache.window_beg} "
                                f"snap_seq={pg._ring_backup_seq} has_snap={has_snap}"
                            )
                    except Exception as e:
                        xlogger.warning(
                            f"[prompt-offload] cold restore failed "
                            f"({type(e).__name__}: {e}); dropping entry, full re-prefill"
                        )
                        try:
                            self._cold_store.drop(rec["id"], "restore failed")
                        except Exception:
                            pass
                        cached = self._cached_ids if self._cache_valid else None
                        cold_partial = False
                        prefill_ids = ids_cpu
        if cached is not None and not cold_partial:
            clen = cached.shape[-1]
            m = min(clen, n_prompt)
            prefix_ok = torch.equal(ids_cpu[:, :m], cached[:, :m])
            cpos = self._cached_pos
            # Reuse only when the new prompt strictly EXTENDS the snapshot and the
            # cache overshoot is small: -1 (at rest -- the last bonus is emitted but
            # K/V-committed by the next verify) up to a few extra committed drafts
            # (mid-round stop). Trimming those few tokens is SWA-ring-safe: the
            # 1280-deep ring still holds every position below the trim point, and
            # swa_len truncation ignores the tail slots. Large rewinds (edited or
            # re-rendered history) are NOT ring-safe -> full reset + re-prefill.
            overshoot = cpos - clen
            start = min(cpos, clen)
            # Negative overshoot down to -(W+1): a mid-queue stop leaves up to
            # W+1 decided-but-uncommitted tokens (common with DFlash's larger
            # windows). Reuse stays safe at ANY pending length: no rewind
            # happens -- prefill continues FORWARD from cpos, rewriting those
            # tokens' K/V (the ring only ever moves forward here).
            if (prefix_ok and m == clen and n_prompt > start
                    and -(self.mtp_window + 1) <= overshoot <= 8
                    and (not self._hybrid or overshoot <= 0)
                    and max(0, clen - (getattr(self.tp_group.model.config,
                                               "sliding_window", 0) or 0))
                    >= pg.cache.window_beg):
                # Full SWA window coverage (clen - sw >= wb), not just clen >= wb:
                # the reuse trims to clen and the prefill's first chunk attends
                # [clen - sw, clen]; a just-shifted ring (fill near sw) with
                # overshoot > 0 leaves [clen - sw, wb) stale -> copy/paste.
                reuse = True
                if cpos > clen:
                    pg.mtp_set_seq_len(clen)   # distributed trim of unemitted drafts
                # DFlash: the draft KV context for the reused prefix is still
                # valid (same lineage); trim its length to the prefill start.
                if getattr(self.mtp_drafter, "is_dflash", False):
                    self.mtp_drafter.trim(start)
                pg.abort_flag.clear()
                prefill_ids = ids_cpu[:, start:]
                xlogger.info(
                    f"MP MTP prompt cache hit: reusing {start} tokens, "
                    f"prefilling {n_prompt - start} new"
                )
            elif (self._prompt_boundary > 0
                    and (n_prompt > self._prompt_boundary
                         or (n_prompt == self._prompt_boundary
                             and not self._hybrid))
                    and self._prompt_boundary <= clen
                    and torch.equal(ids_cpu[:, : self._prompt_boundary],
                                    cached[:, : self._prompt_boundary])
                    and (pg.restore_prompt_gdn_row(0, self._prompt_boundary)
                         if self._hybrid
                         else pg.restore_prompt_ring(self._prompt_boundary))):
                # History diverges at/after the original prompt boundary (clients
                # commonly strip thought channels when re-rendering assistant turns).
                # The saved SWA ring makes the rewind EXACT -- no recompute; only the
                # re-rendered tail is prefilled, the big prompt stays cached.
                restored = True
                restore_pos = self._prompt_boundary
                pg.abort_flag.clear()
                if n_prompt == self._prompt_boundary:
                    # Exact prompt restart (e.g. concurrent identical requests): the
                    # lineage generated past the boundary, so the live ring no longer
                    # covers it -- but the boundary snapshot does. Restore and rewrite
                    # the last token for fresh logits (same semantics as the cold-path
                    # exact match and the batch clone; prefill appends at
                    # current_seq_len, so the cache must sit AT boundary-1). Hybrid
                    # is excluded above: a one-token GDN rewind needs verify staging.
                    restore_pos -= 1
                    pg.truncate_cache(restore_pos)
                # Full SWA window coverage at the rewind point (same rule as the hot
                # reuse gate, 2a6f015, and the cold restore): the snapshot's ring
                # origin (window_beg) can sit ABOVE restore_pos - sw when the ring
                # shifted in chunks during a reuse prefill, leaving [restore_pos-sw,
                # window_beg) stale -> the model attends a prior reply's K/V and
                # copy/pastes it (first regen fine, a later regen after a reuse
                # prefill repeats). The snapshot only holds [window_beg, boundary),
                # so it cannot cover that band -- fall back to a clean re-prefill.
                _sw = getattr(self.tp_group.model.config, "sliding_window", 0) or 0
                if not self._hybrid and max(0, restore_pos - _sw) < pg.cache.window_beg:
                    pg.mtp_reset_cache()
                    restored = False
                    restore_pos = 0
                    start = 0
                    prefill_ids = ids_cpu
                    cold_partial = True   # decision made: skip the hot partial block below
                    self._cache_valid = False
                    self._reprocess_gate(n_prompt, "boundary restore SWA window uncovered", job=job)
                    xlogger.info(
                        "MP MTP prompt cache restore: boundary snapshot leaves the SWA "
                        "window uncovered at the rewind point; full re-prefill"
                    )
                else:
                    prefill_ids = ids_cpu[:, restore_pos:]
                    xlogger.info(
                        f"MP MTP prompt cache restore: rewound to prompt boundary "
                        f"{self._prompt_boundary}, prefilling "
                        f"{n_prompt - restore_pos} re-rendered/new tokens"
                    )
            else:
                if prefix_ok:
                    why = (f"cache overshoot {overshoot} outside "
                           f"[{-(self.mtp_window + 1)}, 8]"
                           if not (-(self.mtp_window + 1) <= overshoot <= 8)
                           else "prompt does not extend the cached sequence")
                else:
                    diff = (ids_cpu[0, :m] != cached[0, :m]).nonzero()
                    at = int(diff[0]) if diff.numel() else m
                    why = f"history diverges at token {at} (re-rendered/edited prompt?)"
                    if os.environ.get("EXL2_PROMPT_CACHE_DEBUG", "0") == "1":
                        a0 = max(0, at - 8)
                        xlogger.info(
                            f"[pcache] diverge@{at} "
                            f"cached={self.tokenizer.decode(cached[:, a0:at + 16], decode_special_tokens=True)[0]!r} "
                            f"incoming={self.tokenizer.decode(ids_cpu[:, a0:at + 16], decode_special_tokens=True)[0]!r}")
                xlogger.info(f"MP MTP prompt cache miss: {why}; full re-prefill")
        partial_scalar = False
        if (not reuse and not restored and not cold_partial
                and cached is not None and not self._hybrid):
            # Own-lineage partial prefix: the prompt diverges from the cached history
            # (edited/regenerated turn) but shares a long prefix. Rewind to the
            # divergence point and prefill only the suffix.
            min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
            sw = getattr(self.tp_group.model.config, "sliding_window", 0) or 0
            m = min(cached.shape[-1], n_prompt)
            match = _prefix_match_len(ids_cpu, cached, m)
            p = min(match, self._cached_pos)
            start_p = p if n_prompt > p else p - 1
            # Require the ring to cover the SWA window at start_p ([start_p-sw,
            # start_p]); truncating further back reads stale K/V ("several replies
            # back"). When generation shifted the live ring past the divergence (a
            # regenerate/edit to an earlier turn), the prompt-boundary ring snapshot
            # still holds that region -- restore it first to make the prefix ring-safe
            # (the same rewind the cold path does, without the disk H2D).
            wb_eff = pg.cache.window_beg
            snap_boundary = 0
            if max(0, start_p - sw) < wb_eff and self._prompt_boundary >= p:
                snap = pg.ring_snapshot_meta(None)
                if (snap is not None and snap[0] == self._prompt_boundary
                        and max(0, start_p - sw) >= snap[1]):
                    wb_eff = snap[1]
                    snap_boundary = self._prompt_boundary
            if (match >= min_len and p > 0 and max(0, start_p - sw) >= wb_eff
                    and (start_p == 0 or start_p - 1 >= self._mtp_seed_floor(0))):
                if snap_boundary:
                    # Skip the cold offload (it would pop the snapshot we just used);
                    # the row continues hot from the divergence point.
                    pg.restore_prompt_ring(snap_boundary)
                else:
                    self._offload_scalar_lineage()
                # Rewind to the ACTUAL prefill start: prefill appends at
                # current_seq_len, so the exact-match last-token rewrite (start=p-1)
                # must truncate to p-1, not p (crash.txt CRASH 1 off-by-one).
                pg.truncate_cache(start_p)
                start = start_p
                prefill_ids = ids_cpu[:, start:]
                partial_scalar = True
                xlogger.info(
                    f"MP MTP prompt cache partial reuse: rewound to shared prefix "
                    f"{p}, prefilling {n_prompt - start} new"
                )
        if not reuse and not restored and not cold_partial and not partial_scalar:
            # ANY full from-scratch prefill over the cap is blocked (brand-new
            # prompts included); natural growth past the cap rides the partial
            # paths above. Gate BEFORE any mutation so a corrected retry still
            # finds a live lineage intact.
            self._reprocess_gate(n_prompt, why, job=job)
            # Tier the discarded lineage to RAM (opt-in) before the full reset.
            self._offload_scalar_lineage()
            pg.mtp_reset_cache()
        # Adapter identity for row 0 (§13): after the decision (reset zeroes it).
        pg.set_row_lora(0, job_lid)
        self._mm_add(job)
        self._cached_lora = job_lid
        self._cached_salt = job_salt
        # EXL2_PROMPT_CACHE_DEBUG=1: dump the resolved prompt-cache decision and the
        # KV/ring/snapshot bookkeeping so a degeneration turn can be pinned to a branch
        # and a position. Key tells: branch=partial/reset while bnd>0 and snap_seq!=bnd
        # means the exact boundary restore was skipped (snapshot consumed/mismatched);
        # start < wb means the prefill starts below the live SWA ring origin.
        if os.environ.get("EXL2_PROMPT_CACHE_DEBUG", "0") == "1":
            _br = ("reuse" if reuse else "restore" if restored else
                   "cold" if cold_partial else "partial" if partial_scalar else "reset")
            _clen = cached.shape[-1] if cached is not None else -1
            xlogger.info(
                f"[pcache] branch={_br} n={n_prompt} start={start} cpos={self._cached_pos} "
                f"clen={_clen} seq={pg.cache.current_seq_len} wb={pg.cache.window_beg} "
                f"bnd={self._prompt_boundary} snap_seq={pg._ring_backup_seq} "
                f"offload={int(self.offload_enabled)}"
            )
            if (not reuse and not restored and self._prompt_boundary > 0
                    and n_prompt > self._prompt_boundary):
                xlogger.info(
                    f"[pcache] boundary restore NOT taken: bnd={self._prompt_boundary} "
                    f"snap_seq={pg._ring_backup_seq} (match={pg._ring_backup_seq == self._prompt_boundary}) "
                    f"-> fell back to {_br}"
                )
        _d = getattr(self.mtp_drafter, "drafter", self.mtp_drafter)
        _eagle = type(_d).__name__ == "EagleMistralDrafter"
        driver = MTPMPDriver(pg, self.mtp_drafter, window=self.mtp_window,
                             heal=not _eagle)
        dflash = getattr(self.mtp_drafter, "is_dflash", False)

        # Clear the GLOBAL MP prefill abort flag before EVERY prefill (all paths).
        # _signal_abort sets it on a disconnect; the reuse/restore paths clear it but
        # the fresh/reset path did not, so a prior disconnected job left it set and the
        # next fresh prefill's workers aborted per-chunk -> forward_state returned None
        # -> "0 tokens generated in 0 seconds" (user log 20:46). A disconnect of THIS
        # job re-sets it during prefill, so clearing here is safe.
        pg.abort_flag.clear()
        time_start = time.perf_counter()
        # Absolute position the suffix prefill starts at (0 on a fresh cache) --
        # the built-in drafter appends its own KV there on reuse/restore.
        _prefill_p0 = pg.cache.current_seq_len
        if dflash:
            # DFlash: the prefill also returns the per-token aux states (the
            # target-layer residual taps) that become the draft KV context.
            r = pg.forward_state(prefill_ids, last_id_only=True, cpu_logits=True,
                                 return_row_aux=True)
            logits, state, aux = r if r is not None else (None, None, None)
        else:
            logits, state = pg.forward_state(prefill_ids, last_id_only=True, cpu_logits=True)
            aux = None
        time_prefill = time.perf_counter() - time_start
        if logits is None or job.abort_event.is_set():
            # Client disconnected during prefill: every rank aborted at the same chunk
            # boundary (collective flag in model.forward). Stop instead of generating.
            self._cache_valid = False
            self._finish(job, "abort", 0, "", time_start, time_prefill, time_start)
            return

        # Bound generation by cache depth (same cap as the batch admission path):
        # a verify round writes W extra rows past the current position, so an
        # uncapped client max_tokens larger than the remaining depth would push
        # current_seq_len past max_seq_len and desync the incremental gather.
        depth = self._job_depth(job)
        cap = max(0, depth - n_prompt - self.mtp_window)
        if job.max_new_tokens > cap:
            xlogger.info(
                f"MP MTP: capping max_new_tokens {job.max_new_tokens} -> {cap} "
                f"(cache depth {depth}, prompt {n_prompt}, verify headroom "
                f"{self.mtp_window})"
            )
            job.max_new_tokens = cap

        # Save every rank's SWA ring at THIS prompt's end -- on every path (fresh,
        # extension, restore). A client that re-renders generated history (e.g.
        # strips thought channels) always diverges at the PREVIOUS prompt's end
        # (the latest assistant turn), so the latest snapshot is exactly the one
        # the next reply needs: each reply restores to the previous prompt boundary
        # and prefills only the last rendered turn + the new message -- a constant
        # tail, instead of re-prefilling the whole rendered history every turn.
        # One backup buffer (~262 MB/rank), replaced per job; no growth.
        # ALWAYS snapshot, at ANY prompt length: this hot ring backup is what makes
        # the boundary-restore work, and the append-only chat contract depends on it
        # even for short prompts (a thinking-on chat strips the thought channel on
        # re-render and diverges at the boundary from turn 1). EXL2_PCACHE_SAVE_MIN
        # gates only the COLD RAM/disk tier below -- not this hot snapshot.
        pg.snapshot_prompt_ring()
        self._prompt_boundary = n_prompt

        # begin() takes the FULL prompt: its token history and heal base use absolute
        # cache positions. logits/state are the last row of the suffix forward, which
        # is the last prompt token on both the reuse and the fresh-prefill paths.
        # DFlash: the aux rows cover only the tokens prefilled THIS job, at aux_p0
        # (0 fresh, the reuse start, or the OLD boundary captured at restore time --
        # self._prompt_boundary already holds the NEW prompt length here).
        if dflash:
            # The aux rows cover exactly the tokens prefilled THIS job, at the
            # prefill start -- on EVERY path (fresh 0, reuse `start`, boundary
            # restore `restore_pos`, partial rewind / cold partial `start`). The
            # old `start if reuse else (restore_pos if restored else 0)` gave 0
            # for the partial/cold paths, feeding the suffix aux at position 0 and
            # corrupting the draft context (misaligned -> stale-tail drafts).
            aux_p0 = start if (reuse or partial_scalar or cold_partial) else (
                restore_pos if restored else 0)
            # Trim the aux-fed draft context to the prefill start on the restore /
            # partial paths too (the hot-reuse branch already trims). Without this
            # the drafter keeps the previous job's longer frontier and drafts from
            # a stale context after a boundary/partial rewind.
            if (restored or partial_scalar) and aux_p0 > 0:
                self.mtp_drafter.trim(aux_p0)
            driver.begin(job.input_ids, logits, state, aux=aux, aux_p0=aux_p0)
        else:
            driver.begin(job.input_ids, logits, state, prefill_start=_prefill_p0)

        gen_ids: List[int] = []
        all_ids: List[int] = []   # every consumed token, incl. suppressed stop tokens
        self._job_all_ids = all_ids
        seq_ids = job.input_ids.clone()
        emitted = ""
        new_tokens = 0
        time_gen_start = time.perf_counter()

        def decode_full() -> str:
            if not gen_ids:
                return ""
            return self.tokenizer.decode(
                torch.tensor([gen_ids], dtype=torch.long),
                decode_special_tokens=job.decode_special_tokens,
            )[0]

        def pending_text() -> str:
            full = decode_full()
            return full[len(emitted) :] if full.startswith(emitted) else ""

        while new_tokens < job.max_new_tokens:
            if job.abort_event.is_set():
                break

            ban = list(stop_tokens) if new_tokens < job.min_new_tokens else None
            tok = int(driver.step(settings, self.tokenizer, seq_ids, ban_tokens=ban,
                                  filters=job.filters or None))
            all_ids.append(tok)
            new_tokens += 1
            self._scalar_progress = (new_tokens, job.max_new_tokens, time_gen_start)
            if new_tokens % 256 == 0:
                self._vram_watch(f"scalar {new_tokens} tok")
            seq_ids = torch.cat([seq_ids, torch.tensor([[tok]], dtype=torch.long)], dim=-1)

            if tok in stop_tokens:
                if new_tokens > job.min_new_tokens:
                    flush = pending_text()
                    self._finish(
                        job,
                        "stop_token",
                        new_tokens,
                        emitted + flush,
                        time_start,
                        time_prefill,
                        time_gen_start,
                        stop_token=tok,
                        extra_text=flush,
                    )
                    return
                # Below min_new_tokens: keep generating, don't emit the stop token
                continue

            gen_ids.append(tok)
            # Hold back a trailing incomplete UTF-8 character: the lossy decode
            # renders it as U+FFFD, and consuming that into `emitted` breaks the
            # startswith prefix check PERMANENTLY once the character completes
            # (every later chunk suppressed, final flush "" -> the stream freezes
            # mid-thought at the replacement char). The plain streaming generator
            # holds incomplete characters the same way; the final flush below
            # decodes untrimmed, so nothing is lost at the limit.
            full = decode_full().rstrip("\ufffd")
            if not full.startswith(emitted):
                # Unstable prefix (multi-byte character in progress); wait
                continue
            emit_text, matched, hold = matcher.feed(full[len(emitted) :], full)
            if matched is not None:
                self._finish(
                    job,
                    "stop_string",
                    new_tokens,
                    emitted + emit_text,
                    time_start,
                    time_prefill,
                    time_gen_start,
                    stop_string=matched,
                    extra_text=emit_text,
                )
                return
            if hold:
                continue
            if emit_text:
                emitted += emit_text
                self._put(
                    job,
                    {
                        "stage": "streaming",
                        "identifier": job.identifier,
                        "text": emit_text,
                        "token_ids": torch.tensor([[tok]], dtype=torch.long),
                        "eos": False,
                    },
                )

        flush = pending_text()
        self._finish(
            job,
            "max_new_tokens",
            new_tokens,
            emitted + flush,
            time_start,
            time_prefill,
            time_gen_start,
            extra_text=flush,
        )

    # ------------------------------------------------------------------ multi-batch scheduler

    def _pq_tag(self, j):
        """Arrival time + prompt length + reprocess-abuse flag (set once).

        Fingerprint = hash of the prompt's first 256 tokens ONLY. A growing
        conversation keeps its prefix while its length changes every turn, so a
        length bucket would mint a fresh fingerprint each reply and reset the
        strike history — the 300s penalty then never fired on real re-prefill
        abuse (2026-12-10 log: strikes landed only when two turns happened to
        share a 1024-token bucket, and the next turn always sailed through).
        The strike HISTORY is updated at admission when a full re-prefill is
        detected; here we only read it, so ordering reflects past behavior.
        """
        if not hasattr(j, "_pq_arrival"):
            j._pq_arrival = time.monotonic()
            try:
                ids = j.input_ids
                j._pq_len = int(ids.shape[-1])
                # Auxiliary best-effort passes never fingerprint/strike/hold: they
                # re-render a bounded window each turn (short stable prefix), which
                # the abuse heuristic would otherwise misread as cache-dodging.
                if j._pq_len >= self.reprocess_min_tokens and not getattr(j, "aux_pass", False):
                    head = ids[0, :min(256, j._pq_len)].to(torch.long).cpu().numpy().tobytes()
                    j._pq_fp = hash(head)
                    now = time.monotonic()
                    hist = self._reprocess_hits.get(j._pq_fp)
                    if hist:
                        hist[:] = [t for t in hist if now - t <= self.reprocess_window_s]
                        j._pq_abuser = len(hist) >= self.reprocess_strikes
                    else:
                        j._pq_abuser = False
                    if j._pq_abuser:
                        xlogger.info(
                            f"Priority scheduler: reprocess abuser flagged "
                            f"({len(hist)} strikes/{self.reprocess_window_s}s, "
                            f"{j._pq_len} tok) — held {self.reprocess_hold_ms} ms "
                            f"+ deprioritized")
                else:
                    j._pq_fp = None
                    j._pq_abuser = False
            except Exception:
                j._pq_len = 1 << 30
                j._pq_fp = None
                j._pq_abuser = False

    def _pq_key(self, j, now=None):
        """Shortest-first; reprocess abusers rank behind well-behaved traffic; aged jobs
        promote ahead of everything (FIFO among themselves) to bound starvation. Abusers
        age on the longer reprocess_max_wait_ms — delays for them are intentional.

        Pass a single ``now`` snapshot from the caller when sorting a whole batch:
        one monotonic() per job otherwise lets the aged threshold flip mid-sort and
        costs a syscall per element for no benefit (sort keys are computed once per
        element, but each one re-read the clock)."""
        if now is None:
            now = time.monotonic()
        abuser = getattr(j, "_pq_abuser", False)
        max_wait = (self.reprocess_max_wait_ms if abuser else self.priority_max_wait_ms) / 1000.0
        aged = max_wait > 0 and now - j._pq_arrival >= max_wait
        cls = 0 if aged else (2 if abuser else 1)
        return (cls, 0 if aged else getattr(j, "_pq_len", 1 << 30), j._pq_arrival)

    def _pq_held(self, j):
        """Abuser jobs are held briefly before admission so well-behaved arrivals can
        jump ahead; aging (reprocess_max_wait_ms) overrides the hold."""
        if not getattr(j, "_pq_abuser", False) or self.reprocess_hold_ms <= 0:
            return False
        now = time.monotonic()
        if self.reprocess_max_wait_ms > 0 and \
                now - j._pq_arrival >= self.reprocess_max_wait_ms / 1000.0:
            return False
        return now - j._pq_arrival < self.reprocess_hold_ms / 1000.0

    def _batch_scheduler(self):
        """
        Slot-based concurrency for MP + MTP (max_batch > 1).

        Phases: admit pending jobs into free cache rows as ONE consolidated prefill
        phase (serialized full-chunk prefills back-to-back, no decode rounds between
        admissions; jobs arriving mid-phase join it), then shared batched MTP rounds
        until every active job finishes or new work arrives. Active decode jobs pause
        for the prefill phase and resume at full speed when it ends -- the old
        per-chunk decode interleave starved them to a few t/s for the whole prefill.
        Plain (filters/banned-strings) jobs run solo between batches:
        admission stops, the active batch drains, the plain job runs on its own row
        through the verified streaming path, then batching resumes.

        Prompt-cache isolation: each slot keeps its OWN lineage (ids + position + ring
        snapshot). A job reuses a slot's K/V only if its prompt strictly extends that
        slot's lineage (or restores its prompt boundary); anything else resets the row.
        Cache rows are physically separate batch rows, so slots never share K/V.
        """
        import queue as _thread_queue
        from exllamav2.mtp_mp import MTPMPBatchDriver

        pg = self.tp_group
        # EAGLE seeds its draft from the PREFILL outputs (forward_row_states), which
        # also feed its own-KV prefill -- the decode-shaped heal recommit
        # (forward_state_row) produced a seed inconsistent with that KV (bonus/state
        # position mismatch -> garbage drafts). Skip heal for EAGLE so the seed and
        # the prefilled draft KV come from the same prefill forward.
        _d = getattr(self.mtp_drafter, "drafter", self.mtp_drafter)
        _eagle = type(_d).__name__ == "EagleMistralDrafter"
        _dflash = getattr(self.mtp_drafter, "is_dflash", False)
        # DFlash: the prefill aux already covers the prompt and the mode-B anchor
        # is the pending bonus, so the heal recommit (which would need a row aux
        # forward) is unnecessary -- skip it like EAGLE.
        driver = MTPMPBatchDriver(pg, self.mtp_drafter, window=self.mtp_window,
                                  heal=not _eagle and not _dflash)
        # Invariants for the whole scheduler run: the driver/drafter is fixed
        # once created, and these env switches are read by operators between
        # restarts, not per admission. Reading them once here (instead of on
        # every prefill-phase iteration) keeps the admission loop off the
        # environment dict and makes the batched/serial decision stable for
        # a given batch.
        _sched_debug = os.environ.get("EXL2_SCHED_DEBUG", "0") == "1"
        _bp_on = os.environ.get("EXL2_BATCH_PREFILL", "1") != "0"
        _builtin_drv = hasattr(driver.drafter, "prefill_target_row")
        slots = self._batch_slots
        pending = []
        shutdown = False

        def _tag(j):
            self._pq_tag(j)

        while not shutdown:
            if not pending and not any(s.active for s in slots):
                item = self._bq.get()
                if item is None:
                    break
                _tag(item)
                pending.append(item)
                # Micro-batch window: when the batch is idle, wait briefly for more
                # arrivals before admitting, then admit shortest-first. This lets short
                # prompts arriving alongside (or just after) a long prompt go first —
                # a lone long prompt would otherwise admit immediately and its
                # multi-second prefill stalls everyone. Bounded by batch_window_ms.
                if (self.priority_queue and self.batch_window_ms > 0
                        and not shutdown):
                    deadline = time.monotonic() + self.batch_window_ms / 1000.0
                    while len(pending) < self.max_batch:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        try:
                            more = self._bq.get(timeout=remaining)
                        except _thread_queue.Empty:
                            break
                        if more is None:
                            shutdown = True
                            break
                        _tag(more)
                        pending.append(more)
            while True:
                try:
                    item = self._bq.get_nowait()
                except _thread_queue.Empty:
                    break
                if item is None:
                    shutdown = True
                    break
                _tag(item)
                pending.append(item)
            pending = [j for j in pending if not j.cancelled]
            if shutdown:
                break
            # Shortest-prompt-first admission; aged jobs promote ahead (see _pq_key).
            if self.priority_queue and len(pending) > 1:
                _now = time.monotonic()
                pending.sort(key=lambda j, _now=_now: self._pq_key(j, _now))
                if _sched_debug:
                    xlogger.info(
                        "[sched] priority reorder: "
                        + ", ".join(f"{getattr(j, 'request_id', '?')}:"
                                    f"{j.input_ids.shape[-1]}tok" for j in pending)
                    )
            for j in pending:
                if not hasattr(j, "_fork_eligible"):
                    j._fork_eligible = self._mp_mtp_eligible(j)

            plain = [j for j in pending if not j._fork_eligible]
            if plain:
                while any(s.active for s in slots):
                    self._batch_decode_round_safe(slots, driver)
                for j in plain:
                    # Identity discard: plain is a snapshot, and a job may have
                    # been dropped (cancelled) since it was built. Never raise
                    # on an already-consumed job; just skip it.
                    if not _pending_discard(pending, j):
                        continue
                    if j.cancelled:
                        continue
                    r = next(i for i, s in enumerate(slots) if not s.active)
                    # Mark the row occupied so the admission gate (_busy_count)
                    # sees the plain solo run as a busy slot.
                    slots[r].job = j
                    g = ExLlamaV2StreamingGenerator(
                        _MPModelAdapterRow(pg, r), _MPCacheProxyRow(pg, r),
                        self.tokenizer,
                    )
                    try:
                        self._run_job_streaming(j, streaming=g, row=r)
                    except Exception as e:
                        self._put(j, e)
                    finally:
                        slots[r].job = None
                continue

            # Consolidated prefill phase: admit every queued eligible job back-to-back
            # (full-chunk prefills, NO decode rounds between admissions). Jobs arriving
            # DURING the phase are drained from _bq at each admission boundary and join
            # the same phase -- one decode pause instead of one per arrival. The drain
            # is non-blocking, so no waiting is added: the phase ends as soon as the
            # queue is empty or slots / VRAM headroom run out. Active decode jobs pause
            # for the phase and resume at full speed when it ends.
            phase_admits = 0
            phase_tokens = 0
            while not shutdown:
                while True:
                    try:
                        item = self._bq.get_nowait()
                    except _thread_queue.Empty:
                        break
                    if item is None:
                        shutdown = True
                        break
                    _tag(item)
                    pending.append(item)
                if shutdown:
                    break
                pending = [j for j in pending if not j.cancelled]
                for j in pending:
                    if not hasattr(j, "_fork_eligible"):
                        j._fork_eligible = self._mp_mtp_eligible(j)
                eligible = [j for j in pending
                            if j._fork_eligible and not self._pq_held(j)]
                if not eligible:
                    break
                # Shortest-prompt-first; aged jobs promote ahead (see _pq_key).
                if self.priority_queue and len(eligible) > 1:
                    _now = time.monotonic()
                    eligible.sort(key=lambda j, _now=_now: self._pq_key(j, _now))
                # BATCHED PREFILL (EXL2_BATCH_PREFILL, default ON): admit up to one
                # job per free row, run the prompt-cache decision for each (deferred
                # plans), then prefill the whole group in lockstep batched forwards.
                # Built-in-MTP drafters (per-position state prefill) stay serial.
                # _bp_on / _builtin_drv are cached once for the scheduler run
                # (see top of _batch_scheduler).
                if _bp_on and not _builtin_drv and len(eligible) > 1:
                    free = [i for i, s in enumerate(slots)
                            if not s.active and s.job is None]
                    if free and self._vram_admit_ok(slots):
                        plans = []
                        for j in eligible[:len(free)]:
                            free_now = [i for i, s in enumerate(slots)
                                        if not s.active and s.job is None]
                            if not free_now or j.cancelled:
                                continue
                            if not self._vram_admit_ok(slots):
                                break
                            r = self._choose_slot(slots, free_now, j)
                            if not _pending_discard(pending, j):
                                continue
                            try:
                                self._admit_job(j, slots[r], r, driver, slots,
                                                None, batch_ctx=plans)
                            except Exception as e:
                                if slots[r].job in (None, j):
                                    slots[r].active = False
                                    slots[r].job = None
                                    if not isinstance(e, FullReprocessExceededError):
                                        slots[r].cache_valid = False
                                self._put(j, e)
                        if plans:
                            self._batched_prefill(plans, slots, driver)
                            for p in plans:
                                if p["slot"].active:
                                    phase_admits += 1
                                    phase_tokens += p["n_prompt"]
                            continue
                j = eligible[0]
                free = [i for i, s in enumerate(slots)
                        if not s.active and s.job is None]
                if not free:
                    break
                # VRAM headroom gate: flush idle lineages to RAM if tight, and hold the
                # job (leave it pending) rather than admit into an OOM. It retries after
                # running slots finish and free their prefill scratch.
                if not self._vram_admit_ok(slots):
                    break
                r = self._choose_slot(slots, free, j)
                if not _pending_discard(pending, j):
                    # Already consumed by the batched-prefill attempt above:
                    # either it admitted serially (DFlash takes the serial
                    # path inside _admit_job and appends no plan, so `plans`
                    # stays empty and we fall through here) or its admission
                    # raised after removal. Rebuilding `eligible` from the
                    # remaining pending is the only safe move -- the old
                    # list.remove(j) raised ValueError here and aborted the
                    # whole completion, and re-admitting would double-book
                    # a row that is already active.
                    continue
                if j.cancelled:
                    continue
                try:
                    self._admit_job(j, slots[r], r, driver, slots, pending)
                    if slots[r].active:
                        phase_admits += 1
                        phase_tokens += j.input_ids.shape[-1]
                except Exception as e:
                    if slots[r].job in (None, j):
                        slots[r].active = False
                        slots[r].job = None
                        # A reprocess-gated job raised before any reset (or already
                        # invalidated the snapshot itself): keep the lineage so a
                        # corrected retry still reuses it instead of sailing through
                        # as "first-time" and fully re-prefilling anyway.
                        if not isinstance(e, FullReprocessExceededError):
                            slots[r].cache_valid = False
                    self._put(j, e)
            if phase_admits > 1:
                xlogger.info(
                    f"MP batch: consolidated prefill phase -- {phase_admits} jobs "
                    f"({phase_tokens} tok) prefilled back-to-back; decode resumes now")

            # Held abusers (or transient no-free-slot): avoid a busy spin while waiting.
            if pending and not any(s.active for s in slots):
                time.sleep(0.02)

            # Decode the active batch. Two separate hazards are handled here:
            #
            # 1. `pending` is non-empty but nothing could be admitted (every queued
            #    job is held as a reprocess abuser, or no slot / VRAM headroom is
            #    free). Breaking out of this loop immediately would send the outer
            #    loop straight back to the admission phase, which cannot admit
            #    anything either -- a 100% CPU spin with the GPU idle until the
            #    held jobs age out or a client gives up. So only break for pending
            #    work when a slot is actually free to take it.
            #
            # 2. A round that emits no tokens for any active row (all rows blocked
            #    on a filter/mask edge, or a driver round that produced nothing)
            #    would otherwise re-enter the round instantly and spin the CPU
            #    while the GPU sits at 0%. Back off briefly and bail out after a
            #    bounded number of consecutive empty rounds so the outer loop can
            #    make progress instead of hanging forever.
            empty_rounds = 0
            while any(s.active for s in slots):
                emitted = self._batch_decode_round_safe(slots, driver)
                if not emitted:
                    empty_rounds += 1
                    if empty_rounds >= 64:
                        xlogger.warning(
                            "MP batch: 64 consecutive decode rounds produced no tokens; "
                            "yielding to the scheduler to avoid a busy spin."
                        )
                        break
                    time.sleep(0.002)
                else:
                    empty_rounds = 0
                if pending or shutdown:
                    # Only stop decoding when a free row can actually take the
                    # queued work; otherwise keep generating and let the held jobs
                    # age out (see hazard 1 above).
                    if shutdown or any(
                        not s.active and s.job is None for s in slots
                    ):
                        break
                    continue
                try:
                    item = self._bq.get_nowait()
                except _thread_queue.Empty:
                    continue
                if item is None:
                    shutdown = True
                    break
                _tag(item)
                pending.append(item)
                break

        for i, s in enumerate(slots):
            if s.active:
                self._finish_slot(slots, i, driver, "abort")
        for j in pending:
            if not j.cancelled:
                j.cancelled = True
                self._loop.call_soon_threadsafe(j.queue.put_nowait, {
                    "stage": "streaming",
                    "identifier": j.identifier,
                    "text": "",
                    "token_ids": torch.empty((1, 0), dtype=torch.long),
                    "eos": True,
                    "eos_reason": "cancelled",
                })

    def _batch_decode_round_safe(self, slots, driver):
        """One decode round. Returns the number of tokens emitted (0 when the round
        produced nothing, which the caller uses to detect a busy spin)."""
        self._watch_rounds = getattr(self, "_watch_rounds", 0) + 1
        if self._watch_rounds % 100 == 0:
            self._vram_watch(f"round {self._watch_rounds}")
        try:
            return self._batch_decode_round(slots, driver)
        except Exception as e:
            # A failed round (worker crash, CUDA error) must surface to every live job
            # instead of hanging their streams; invalidate the affected slots.
            for i, s in enumerate(slots):
                if s.active:
                    s.active = False
                    s.cache_valid = False
                    job, s.job = s.job, None
                    s.state = None
                    if job is not None and not job.cancelled:
                        self._put(job, e)
            raise

    def _choose_slot(self, slots, free, job):
        """Prefix affinity: prefer the free slot whose cached lineage shares the longest
        prefix with the job's prompt (chat continuations land on their own slot). Any
        free slot is correct -- _admit_job reuses or resets based on the exact check.

        Rank by the SHARED prefix length (_prefix_match_len), not an exact full-prefix
        match: a thought-stripped / re-rendered continuation diverges at the assistant
        reply, so an exact-match test sees no match and scatters it onto the coldest
        free slot -- away from its own lineage -- forcing a full re-prefill. The shared
        prefix still identifies its slot, where _admit_job's boundary-restore / partial
        rewind reuses the document.

        With RAM offload enabled, a COLD lineage may match better than any free slot's
        hot lineage; then (or when nothing hot matches) pick the COLDEST free slot so
        the least-valued idle lineage is the one evicted to RAM."""
        best, best_len = free[0], -1
        ids_cpu = job.input_ids.cpu()
        min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
        job_lid = getattr(job, "lora_id", 0)
        job_salt = getattr(job, "cache_salt", "") or ""
        for i in free:
            s = slots[i]
            if not s.cache_valid or s.cached_ids is None:
                continue
            if s.cached_lora != job_lid or s.cached_salt != job_salt:
                continue  # lineage identity differs (§13 / tenant) -- no affinity
            m = min(s.cached_ids.shape[-1], ids_cpu.shape[-1])
            match = _prefix_match_len(ids_cpu, s.cached_ids, m)
            if match >= min_len and match > best_len:
                best, best_len = i, match
        if self.offload_enabled:
            cold = self._cold_store.match(ids_cpu, min_len, lora_id=job_lid, salt=job_salt)
            cold_len = cold[1] if cold is not None else -1
            if cold_len > best_len or best_len < 0:
                return min(free, key=lambda i: (slots[i].last_used, slots[i].hits))
        return best

    def _clone_source(self, slots, r, ids_cpu, lora_id=0, salt=""):
        """Best shared-prefix K/V source among the OTHER slots for a job whose own
        lineage did not match: (slot index, clone position) or None. Only sources
        with the SAME adapter identity (§13) AND tenant cache_salt qualify.

        Active slots offer their prompt + emitted-so-far (conservative: the committed
        cache can lag the emitted ids by at most the pending queue, and the clone
        position is clamped to the committed seq_lens anyway); free slots offer their
        recorded lineage. The position must sit inside the source's live SWA ring
        (>= its window origin) -- a long-lived slot whose ring has shifted past the
        shared prefix cannot serve it (SWA K/V is gone; full layers alone are not a
        valid state). Runs between rounds, so an active source's prefix is stable."""
        if os.environ.get("EXL2_BATCH_KV_CLONE", "1") == "0":
            return None
        min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
        sw = getattr(self.tp_group.model.config, "sliding_window", 0) or 0
        n = ids_cpu.shape[-1]
        cache = self.tp_group.cache
        best = None
        job_lid = lora_id
        job_salt = salt
        for i, s in enumerate(slots):
            if i == r:
                continue
            # A slot mid-admission (job assigned but not yet active) has its prefill
            # DEFERRED in batched mode: seq_lens[i] is rewound/reset pending the batched
            # forward while cached_pos still reflects the old lineage. Cloning from it
            # asserts (clone_row: position > live seq_lens). Only stable slots qualify.
            if s.job is not None and not s.active:
                continue
            if s.active:
                if s.state is None:
                    continue
                if getattr(s.job, "lora_id", 0) != job_lid:
                    continue  # K/V identity differs (§13)
                if (getattr(s.job, "cache_salt", "") or "") != job_salt:
                    continue  # tenant namespace differs
                src_ids = s.state.seq_ids
                pos = cache.seq_lens[i]
            elif s.cache_valid and s.cached_ids is not None:
                if s.cached_lora != job_lid or s.cached_salt != job_salt:
                    continue
                src_ids = s.cached_ids
                pos = s.cached_pos
            else:
                continue
            if self._hybrid:
                # Recurrent state below the source's live frontier exists only at
                # its prompt-boundary GDN snapshot. Clone AT that boundary: the new
                # prompt must share the source's ENTIRE prompt (the shared document
                # / system-prefix case); the divergent suffix prefills fresh.
                bnd = s.prompt_boundary
                if bnd < min_len or bnd > n or bnd > src_ids.shape[-1]:
                    continue
                if not torch.equal(ids_cpu[0, :bnd], src_ids[0, :bnd]):
                    continue
                if best is None or bnd > best[1]:
                    best = (i, bnd)
                continue
            wb = cache.window_begs[i]
            m = min(src_ids.shape[-1], n, pos)
            if m < min_len or max(0, m - sw) < wb:
                continue
            a, b = ids_cpu[0, :m], src_ids[0, :m]
            if torch.equal(a, b):
                match = m
            else:
                diff = (a != b).nonzero()
                match = int(diff[0]) if diff.numel() else m
            # The cloned ring must cover the SWA window at the clone position
            # ([max(0, match - sw), match]); a source whose ring shifted past that
            # cannot serve a valid state (lower window K/V gone -> stale attention).
            # The window lower bound CLAMPS at 0: a position below the window size
            # attends [0, match), which a ring from origin 0 fully covers.
            if match < min_len or max(0, match - sw) < wb:
                continue
            if best is None or match > best[1]:
                best = (i, match)
        return best

    def _offload_slot(self, slot, r):
        """Tier an idle slot's lineage to RAM before its row is reused (opt-in).
        Failure-soft: any error skips the offload and the row resets/re-prefills
        exactly as it would without the feature. Never allocates VRAM."""
        if not self.offload_enabled or not slot.cache_valid or slot.cached_ids is None:
            return
        pg = self.tp_group
        if getattr(pg.cache, "paged", False) and \
                os.environ.get("EXL2_PAGED_COLD", "1") == "0":
            # Kill switch: page-aware cold pack (tp_mp._pack_row_offload_paged)
            # disabled -- pages are freed on reset instead (pre-fix behaviour).
            return
        pos = pg.cache.seq_lens[r]
        min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
        if pos < min_len or pos != slot.cached_pos:
            if os.environ.get("EXL2_PCACHE_DBG", "0") == "1":
                xlogger.info(f"[pcache-dbg] slot {r} save skipped: pos={pos} "
                             f"cached_pos={slot.cached_pos} min_len={min_len}")
            return
        # Short lineages are not worth tiering to RAM/disk: the pack + D2H costs more
        # than a fast re-prefill, and they churn the cold store. EXL2_PCACHE_SAVE_MIN
        # (default 2048) skips the cold save below the threshold; the hot VRAM row still
        # serves immediate continuations for free.
        save_min = int(os.environ.get("EXL2_PCACHE_SAVE_MIN", "2048"))
        if pos < save_min:
            if os.environ.get("EXL2_PCACHE_DBG", "0") == "1":
                xlogger.info(f"[pcache-dbg] slot {r} save skipped: pos={pos} "
                             f"< save_min={save_min}")
            return
        # Pre-pack dedup: if this exact lineage is already cold-stored, skip the
        # D2H pack (seconds for a long lineage) and keep the existing entry hot.
        # Cross-tenant churn otherwise re-packs the same idle lineage on every
        # eviction. The ring-snapshot origin matches put()'s snap_wb key.
        _meta = pg.ring_snapshot_meta(r)
        _snap_wb = _meta[1] if _meta is not None else None
        _dup = self._cold_store.find_identical(
            slot.cached_ids, pos, pg.cache.window_begs[r], slot.prompt_boundary,
            slot.cached_lora, slot.cached_salt, _snap_wb)
        if _dup is not None:
            self._cold_store.touch(_dup)
            if os.environ.get("EXL2_PCACHE_DBG", "0") == "1":
                xlogger.info(f"[pcache-dbg] slot {r} save skipped: identical cold "
                             f"lineage already stored ({pos} tok)")
            return
        try:
            _t0 = time.perf_counter()
            if os.environ.get("EXL2_OFFLOAD_DEBUG", "0") == "1":
                xlogger.info(f"[offload-dbg] slot {r} save start (pos={pos})")
            if not self._cold_store.make_room(
                    _estimate_offload_bytes(pg, r, pos, pg.cache.window_begs[r])):
                if os.environ.get("EXL2_PCACHE_DBG", "0") == "1":
                    xlogger.info(f"[pcache-dbg] slot {r} save skipped: make_room "
                                 f"refused (pos={pos})")
                return
            bundle = pg.offload_row(r, pos=pos, wb=pg.cache.window_begs[r],
                                    prompt_boundary=slot.prompt_boundary)
            if bundle is None:
                return
            bundle["salt"] = slot.cached_salt
            rec = self._cold_store.put(bundle, slot.cached_ids, pos,
                                       pg.cache.window_begs[r], slot.prompt_boundary)
            _dt = time.perf_counter() - _t0
            if _dt > 5.0:
                xlogger.warning(
                    f"[prompt-offload] slot {r} lineage save took {_dt:.1f}s "
                    f"(pos={pos}); see EXL2_OFFLOAD_DEBUG=1 phase traces"
                )
            if rec is not None:
                xlogger.info(
                    f"[prompt-offload] slot {r} lineage -> {rec['tier'].upper()} "
                    f"({pos} tok, {bundle['bytes'] / 2**20:.0f} MB); store "
                    f"RAM {self._cold_store.total / 2**20:.0f}/"
                    f"{self._cold_store.cap / 2**20:.0f} MB, "
                    f"DISK {self._cold_store.disk_total / 2**20:.0f}/"
                    f"{self._cold_store.disk_cap / 2**20:.0f} MB, "
                    f"{len(self._cold_store.entries)} entries"
                )
        except Exception as e:
            xlogger.warning(
                f"[prompt-offload] offload slot {r} failed "
                f"({type(e).__name__}: {e}); lineage discarded"
            )

    def _min_free_vram_mib(self):
        """Smallest device-wide free VRAM (MiB) across all ranks. The master can query
        every device via mem_get_info; the tightest card gates admission."""
        try:
            nd = torch.cuda.device_count()
            return min((torch.cuda.mem_get_info(d)[0] / 2**20) for d in range(nd))
        except Exception:
            return float("inf")   # never block admission if the query fails

    def _slot_kv_bytes_per_rank(self):
        """Per-slot preallocated KV bytes for every rank (master + workers), cached.
        The geometry is fixed at load, so query the workers once."""
        cached = getattr(self, "_slot_kv_cache", None)
        if cached is not None:
            return cached
        pg = self.tp_group
        nd = torch.cuda.device_count()
        out = [0] * nd
        out[pg.master_device] = _cache_slot_kv_bytes(pg.cache)
        for dev, w in sorted(pg.workers.items()):
            w.send("exec", (_worker_slot_kv_bytes, ()))
        for dev, w in sorted(pg.workers.items()):
            out[dev] = w.recv()
        self._slot_kv_cache = out
        return out

    def _effective_free_vram_mib(self, free_count):
        """Free VRAM credited with the preallocated KV of the FREE slots. Each free
        slot's KV is already resident (reserved at load), so admitting into it spends
        no new KV VRAM -- counting it back lets concurrent slots admit instead of the
        gate serializing them on the tightest card. Min across ranks, like the raw
        free-VRAM figure."""
        try:
            nd = torch.cuda.device_count()
            slot_kv = self._slot_kv_bytes_per_rank()
            return min(torch.cuda.mem_get_info(d)[0] / 2**20
                       + free_count * slot_kv[d] / 2**20 for d in range(nd))
        except Exception:
            return float("inf")   # never block admission if the query fails

    def _vram_admit_ok(self, slots):
        """Gate a new admission on VRAM headroom for the prefill scratch. The KV for
        every slot is preallocated at load, so a FREE slot's KV is credited back to
        the free-VRAM figure (_effective_free_vram_mib) -- admitting into a free row
        spends no new KV, and concurrent slots must not serialize on the tightest
        card. When still below the headroom, flush idle slot lineages to the RAM cold
        tier (releasing their ring-snapshot / draft-shadow VRAM); if still short, hold
        the job only while a running slot can finish and free scratch -- never stall
        an idle device. Tunable via EXL2_ADMIT_VRAM_HEADROOM_MB (0 disables the gate)."""
        headroom = int(os.environ.get("EXL2_ADMIT_VRAM_HEADROOM_MB", "1500"))
        if headroom <= 0:
            return True
        free_count = sum(1 for s in slots if not s.active and s.job is None)
        if self._effective_free_vram_mib(free_count) >= headroom:
            return True
        flushed = False
        for i, s in enumerate(slots):
            if not s.active and s.job is None and s.cache_valid:
                self._offload_slot(s, i)
                s.cache_valid = False
                flushed = True
        if flushed:
            xlogger.info(
                f"[admit] VRAM tight (free {self._min_free_vram_mib():.0f} MiB < "
                f"{headroom} MiB headroom); flushed idle lineages to RAM")
            # Only a flush can have changed free VRAM since the first query:
            # re-querying unconditionally paid a full mem_get_info pass over
            # every rank on every tight admission even when nothing was
            # flushed and the answer cannot have changed.
            if self._effective_free_vram_mib(free_count) >= headroom:
                return True
        # Still short: wait for a running job to free scratch, but don't deadlock if
        # nothing is running (idle-but-full device) -- admit and let it proceed.
        return not any(s.active for s in slots)

    def _admit_job(self, job, slot, r, driver, slots, pending=None, batch_ctx=None):
        """Prompt-cache decision + chunked prefill into row r, then arm the MTP row.
        Prefill runs full chunks with no decode rounds (consolidated phase); active
        slots resume when the phase ends. Legacy per-chunk decode interleave is
        opt-in via EXL2_PREFILL_DECODE_INTERLEAVE.

        batch_ctx: when a list (BATCHED PREFILL), run the prompt-cache decision +
        setup, then append a deferred prefill plan and return WITHOUT prefilling --
        the scheduler drives one lockstep batched chunk loop over all plans and arms
        each row via _arm_row. Built-in-MTP jobs (per-position state prefill) are not
        batched; the caller excludes them."""
        # `active` stays False through the whole chunked prefill, so a busy slot is
        # identified by its job reference; admitting into one would reset the row
        # under a running prefill / live driver state.
        if slot.active or slot.job is not None:
            raise RuntimeError(f"admission into busy slot {r}")
        pg = self.tp_group
        ids_cpu = job.input_ids.cpu()
        n_prompt = ids_cpu.shape[-1]
        self._vram_watch(f"admit slot {r} n={n_prompt}")
        # LoRA identity (§13): a lineage may only serve a job with the SAME adapter.
        # Mismatch invalidates the slot's lineage -> every reuse branch below resets.
        job_lid = getattr(job, "lora_id", 0)
        job_salt = getattr(job, "cache_salt", "") or ""
        # Unified paged pool: tag the slot's lineage with the real tenant identity
        # (salt/lora) + prompt ids on every rank BEFORE the prefill binds pages, so
        # cross-tenant isolation holds (registry gates attach by exact identity).
        _pool_mode = getattr(pg.cache, "paged", False)
        # Cross-tenant eviction: tier the PREVIOUS tenant's lineage to the cold
        # store BEFORE invalidating it. The mismatch clear below sets
        # cache_valid=False / cached_ids=None, which makes _offload_slot
        # early-return -- so without this the previous tenant's lineage is
        # discarded on reset and its next turn full re-prefills (the multi-tenant
        # cache-miss). The engine still holds the old lineage's pages here
        # (pool_set_identity only sets pending tags; the bind happens at prefill),
        # so the offload packs the correct K/V. Same-tenant continuations skip this
        # (no mismatch) and keep their hot lineage untouched.
        if slot.cached_lora != job_lid or slot.cached_salt != job_salt:
            self._offload_slot(slot, r)
            slot.cache_valid = False
            slot.cached_ids = None
        if _pool_mode:
            pg.pool_set_identity(r, job_salt, job_lid, ids_cpu[0])
        cached = slot.cached_ids if slot.cache_valid else None
        # EXL2_PROMPT_REUSE=0 (opt-in isolation, default ON): force a full reset +
        # re-prefill every turn on the BATCH path too (the scalar gate at the solo
        # job never covered max_batch_size>1). Bypasses hot reuse / boundary restore
        # / partial / clone / cold restore. A/B tool to pin whether multi-turn
        # degeneration lives in the reuse path vs elsewhere.
        _reuse_off = os.environ.get("EXL2_PROMPT_REUSE", "1") == "0"
        if _reuse_off:
            cached = None
        reuse = False
        why = None
        restored = False
        prefill_ids = ids_cpu
        start = 0
        if cached is not None:
            clen = cached.shape[-1]
            m = min(clen, n_prompt)
            prefix_ok = torch.equal(ids_cpu[:, :m], cached[:, :m])
            # Common-prefix depth vs this slot's lineage. A tail re-render /
            # continuation shares a long prefix; from-scratch cache-dodging shares
            # little. Pool (paged) mode has no partial-prefix rewind, so a re-render
            # that diverges below the prompt boundary full-re-prefills through no
            # fault of the client -- the strike below exempts those (see _pq_common).
            if prefix_ok:
                job._pq_common = m
            else:
                _diff = (ids_cpu[0, :m] != cached[0, :m]).nonzero()
                job._pq_common = int(_diff[0]) if _diff.numel() else m
            cpos = slot.cached_pos
            overshoot = cpos - clen
            start = min(cpos, clen)
            if (prefix_ok and m == clen and n_prompt > start
                    and -(self.mtp_window + 1) <= overshoot <= 8
                    and (not self._hybrid or overshoot <= 0)
                    and max(0, clen - (getattr(self.tp_group.model.config,
                                               "sliding_window", 0) or 0))
                    >= pg.cache.window_begs[r]):
                # SWA window coverage, not just clen >= wb: the reuse trims to clen
                # and the prefill's first chunk attends [clen - sw, clen]. When the
                # live ring just shifted (fill near sw) and overshoot > 0, clen - wb
                # can be < sw, leaving [clen - sw, wb) stale -> the model reads old
                # K/V ("several replies back") = copy/paste. Same full-window rule as
                # the partial / boundary / cold rewind paths.
                reuse = True
                if cpos > clen:
                    pg.mtp_set_seq_len_row(r, clen)
                prefill_ids = ids_cpu[:, start:]
                xlogger.info(
                    f"MP MTP prompt cache hit (slot {r}): reusing {start} tokens, "
                    f"prefilling {n_prompt - start} new"
                )
            elif (prefix_ok and m == n_prompt and n_prompt < clen
                    and not self._hybrid
                    and max(0, n_prompt - 1 - (getattr(self.tp_group.model.config,
                                                       "sliding_window", 0) or 0))
                    >= pg.cache.window_begs[r]):
                # Exact restart of a strict prefix of the lineage (a fresh
                # request on a conversation whose slot grew past it): the
                # live ring still covers the prompt, so rewind to
                # n_prompt-1 and rewrite the last token instead of
                # re-prefilling. The boundary branch below requires
                # n_prompt >= prompt_boundary; this covers shorter prompts.
                # (The REGEX-on A/B request hit exactly this: the first
                # exact restart after growth re-prefilled 20k tokens.)
                start = n_prompt - 1
                pg.truncate_row(r, start)
                prefill_ids = ids_cpu[:, start:]
                restored = True
                xlogger.info(
                    f"MP MTP prompt cache restore (slot {r}): rewound to "
                    f"strict prefix {n_prompt}, prefilling 1 re-rendered "
                    f"token"
                )
            elif (slot.prompt_boundary > 0
                    and (n_prompt > slot.prompt_boundary
                         or (n_prompt == slot.prompt_boundary
                             and not self._hybrid))
                    and slot.prompt_boundary <= clen
                    and torch.equal(ids_cpu[:, :slot.prompt_boundary],
                                    cached[:, :slot.prompt_boundary])
                    and (pg.restore_prompt_gdn_row(r, slot.prompt_boundary)
                         if self._hybrid
                         else pg.restore_prompt_ring_row(r, slot.prompt_boundary))):
                # Pool mode: the prompt-boundary SWA ring snapshot/restore is
                # page-aware (snapshot_swa_ring_paged / restore_swa_ring_paged),
                # so a re-rendered tail (dice roll, thought-channel stripping)
                # rewinds to the boundary and prefills only the tail instead of
                # the whole context -- same as the scalar path. Cross-slot clone
                # / cold restore below stay pool-gated (not page-wired).
                restored = True
                start = slot.prompt_boundary
                if n_prompt == slot.prompt_boundary:
                    # Exact prompt restart: ride the boundary snapshot and rewrite
                    # the last token (mirrors the clone/partial exact-match path).
                    start -= 1
                    pg.truncate_row(r, start)
                # Full SWA window coverage at the rewind point (same rule as the
                # scalar boundary fix, the hot reuse gate, and the partial/cold
                # rewinds): after a reuse prefill the snapshot's ring origin
                # (window_begs[r]) can sit ABOVE start-sw (the ring shifts in
                # chunks), leaving [start-sw, window_beg) stale -> the model
                # attends a prior reply's K/V and copy/pastes it. The snapshot
                # only holds [window_beg, boundary), so it cannot cover that band
                # -> fall back to a clean re-prefill (the partial/clone/cold block
                # below re-decides; a full reset is the safe default).
                _swb = getattr(self.tp_group.model.config, "sliding_window", 0) or 0
                if not self._hybrid and max(0, start - _swb) < pg.cache.window_begs[r]:
                    pg.mtp_reset_row(r)
                    restored = False
                    start = 0
                    prefill_ids = ids_cpu
                    slot.cache_valid = False
                    xlogger.info(
                        f"MP MTP prompt cache restore (slot {r}): boundary snapshot "
                        f"leaves the SWA window uncovered at the rewind point; full re-prefill"
                    )
                else:
                    prefill_ids = ids_cpu[:, start:]
                    xlogger.info(
                        f"MP MTP prompt cache restore (slot {r}): rewound to prompt "
                        f"boundary {slot.prompt_boundary}, prefilling "
                        f"{n_prompt - start} re-rendered/new tokens"
                    )
            else:
                if prefix_ok:
                    why = (f"cache overshoot {overshoot} outside "
                           f"[{-(self.mtp_window + 1)}, 8]"
                           if not (-(self.mtp_window + 1) <= overshoot <= 8)
                           else "prompt does not extend the cached sequence")
                else:
                    at = job._pq_common
                    why = f"history diverges at token {at} (re-rendered/edited prompt?)"
                    if os.environ.get("EXL2_PROMPT_CACHE_DEBUG", "0") == "1":
                        a0 = max(0, at - 8)
                        xlogger.info(
                            f"[pcache] diverge@{at} "
                            f"cached={self.tokenizer.decode(cached[:, a0:at + 16], decode_special_tokens=True)[0]!r} "
                            f"incoming={self.tokenizer.decode(ids_cpu[:, a0:at + 16], decode_special_tokens=True)[0]!r}")
                xlogger.info(f"MP MTP prompt cache miss (slot {r}): {why}")
        partial = False
        cloned = False
        cold_restored = False
        if not reuse and not restored:
            min_len = int(os.environ.get("EXL2_BATCH_CLONE_MIN", "512"))
            clone_on = os.environ.get("EXL2_BATCH_KV_CLONE", "1") != "0" and not _reuse_off
            if _pool_mode:
                # Pool: cross-slot clone / own-partial rewind ride the row-path ring
                # snapshots + physical copy, not wired for pages yet -> re-prefill.
                # Same-slot strict extension (reuse above) still works via grow.
                clone_on = False
            sw = getattr(self.tp_group.model.config, "sliding_window", 0) or 0
            # Candidate 1 -- own-lineage partial prefix: the prompt diverges from this
            # slot's history (edited/regenerated turn, different question on the same
            # document) but shares a long prefix with it. Rewind the slot to the
            # divergence point and prefill only the suffix -- a position truncation,
            # not copies or a re-prefill.
            p_own = 0
            own_snap = 0   # boundary to ring-restore first (0 = live ring already covers)
            if slot.cache_valid and slot.cached_ids is not None and clone_on:
                clen = slot.cached_ids.shape[-1]
                m = min(clen, n_prompt)
                match = _prefix_match_len(ids_cpu, slot.cached_ids, m)
                p = min(match, slot.cached_pos)
                # The live ring covers [window_begs[r], cached_pos]; generating at p
                # attends [max(0, p - sw), p] (window lower bound clamps at 0), so
                # require max(0, p - sw) >= window_begs[r] (full window
                # coverage). Truncating further back leaves the lower SWA window stale
                # -> the model reads old K/V ("several replies back").
                # A regenerate/edit diverges at an EARLIER turn that generation has
                # shifted the live ring past: the prompt-boundary ring snapshot still
                # holds that region, so restoring it first makes the prefix ring-safe
                # (the same rewind the cold path does, without the disk H2D).
                if match >= min_len and 0 < p and not self._hybrid:
                    wb_eff = pg.cache.window_begs[r]
                    if max(0, p - sw) < wb_eff and slot.prompt_boundary >= p:
                        snap = pg.ring_snapshot_meta(r)
                        if (snap is not None and snap[0] == slot.prompt_boundary
                                and max(0, p - sw) >= snap[1]):
                            wb_eff = snap[1]
                            own_snap = slot.prompt_boundary
                    if max(0, p - sw) >= wb_eff and (n_prompt > p or p - 1 >= wb_eff):
                        p_own = p
            # Candidate 2 -- shared-prefix clone from another HOT slot: concurrent
            # requests commonly share a long system / few-shot / document prefix, and
            # a continuation whose own slot is busy would otherwise re-prefill the
            # whole context on a free slot. A physical D2D copy (slots never share
            # live K/V, so the isolation invariant holds).
            src = self._clone_source(slots, r, ids_cpu, lora_id=job_lid, salt=job_salt) if clone_on else None
            p_clone = src[1] if src is not None else 0
            # Candidate 3 -- cold lineage restore from RAM (opt-in offload tier): an
            # idle lineage evicted earlier matches this prompt; H2D its K/V + MTP
            # shadow back instead of re-prefilling.
            cold = (self._cold_store.match(ids_cpu, min_len, lora_id=job_lid, salt=job_salt)
                    if self.offload_enabled and not _reuse_off else None)
            p_cold = cold[2] if cold is not None else 0
            if self.offload_enabled:
                # Longest restorable prefix wins (prefill cost dominates copy cost);
                # ties prefer the cheaper source: own truncate < hot clone < cold H2D.
                best_p = max(p_own, p_clone, p_cold)
            else:
                # Verified precedence: own partial first, then cross-slot clone.
                best_p = p_own if p_own > 0 else p_clone
            if best_p > 0 and best_p == p_own:
                if own_snap:
                    # Regenerate/edit diverging below the live ring origin: rewind the
                    # SWA ring to the boundary snapshot so the shared prefix is
                    # ring-safe, then truncate. Skip the cold offload here -- it would
                    # pop the very snapshot we need; the row continues hot from the
                    # divergence point (full-attn K/V prefix was never overwritten).
                    pg.restore_prompt_ring_row(r, own_snap)
                else:
                    self._offload_slot(slot, r)
                # Exact-match prompt (n_prompt == p): rewrite the last token instead
                # of an empty prefill (idempotent KV rewrite; an empty suffix would
                # leave logits None and abort the job). The rewind must land AT the
                # prefill start: prefill appends at seq_lens[r], so truncating to p
                # while prefilling from p-1 left the row one token past the prompt
                # (crash.txt CRASH 1 off-by-one).
                start = p_own if n_prompt > p_own else p_own - 1
                if max(0, start - sw) >= pg.cache.window_begs[r]:
                    pg.truncate_row(r, start)
                    prefill_ids = ids_cpu[:, start:]
                    partial = True
                    slot.hits += 1
                    xlogger.info(
                        f"MP MTP prompt cache partial reuse (slot {r}): rewound to shared "
                        f"prefix {p_own}, prefilling {n_prompt - start} new"
                    )
                else:
                    # Ring can't cover the SWA window at start -> full re-prefill.
                    # Gate BEFORE the reset: the slot's lineage is still live, so a
                    # corrected retry must still find it (scheduler cleanup keeps
                    # cache_valid for FullReprocessExceededError).
                    self._reprocess_gate(
                        n_prompt, "shared prefix outside the live SWA ring", job=job)
                    pg.mtp_reset_row(r)
                    start = 0
                    prefill_ids = ids_cpu
            elif best_p > 0 and best_p == p_clone:
                self._offload_slot(slot, r)
                i, p = src
                # Clone to the ACTUAL prefill start (the exact-match last-token
                # rewrite clones p-1 rows; _clone_source guarantees p > src ring
                # origin, so p-1 stays inside it). Same off-by-one as truncate.
                start = p if n_prompt > p else p - 1
                if self._hybrid and start != p:
                    # Exact-match rewrite would clone p-1 rows, but the hybrid GDN
                    # state exists only at the source's full position -> reset.
                    # The prompt was processed before (source slot holds it) -> gate.
                    self._reprocess_gate(
                        n_prompt, "hybrid exact-match clone unsupported", job=job)
                    pg.mtp_reset_row(r)
                    start = 0
                    prefill_ids = ids_cpu
                else:
                    pg.clone_row(i, r, start)
                    prefill_ids = ids_cpu[:, start:]
                    cloned = True
                    xlogger.info(
                        f"MP MTP prompt cache clone (slot {r} <- slot {i}): reusing {p} "
                        f"shared-prefix tokens, prefilling {n_prompt - start} new"
                    )
            elif best_p > 0 and cold is not None and best_p == p_cold:
                rec, match_len, p = cold
                # Keep the entry hot in the store while the row's old lineage is
                # offloaded (the cap eviction must not drop the entry we're restoring).
                self._cold_store.touch(rec)
                self._offload_slot(slot, r)
                clen = rec["ids"].shape[-1]
                cpos = rec["pos"]
                boundary = rec["prompt_boundary"]
                overshoot = cpos - clen
                has_snap = rec["snap_wb"] is not None
                if os.environ.get("EXL2_OFFLOAD_DEBUG", "0") == "1":
                    xlogger.info(
                        f"[offload-dbg] slot {r} cold match={match_len} boundary={boundary} "
                        f"p={p} pos={cpos} clen={clen} wb={rec['wb']} "
                        f"snap_wb={rec['snap_wb']} n_prompt={n_prompt}"
                    )
                try:
                    t0 = time.perf_counter()
                    # Restore the FULL lineage state and re-attach its prompt-boundary
                    # ring snapshot, then adopt the lineage. The snapshot is what makes a
                    # COLD thought-stripped continuation behave like a hot one even for a
                    # LONG conversation: it rewinds the SWA ring to the boundary after
                    # generation shifted the ring past it, so only the re-rendered tail
                    # re-prefills -- never the document.
                    # DISK entries materialize first (parallel per-rank reads).
                    bundle = self._cold_store.materialize(rec)
                    if bundle is None:
                        raise IOError("cold restore: disk read failed")
                    pg.restore_row(r, bundle, cpos, attach_snapshot=True)
                    slot.cached_ids = rec["ids"]
                    slot.cached_pos = cpos
                    slot.prompt_boundary = boundary
                    slot.cache_valid = True
                    self._cold_store.consume(rec["id"])
                    wb = pg.cache.window_begs[r]
                    sw = getattr(self.tp_group.model.config, "sliding_window", 0) or 0
                    if (match_len >= clen and n_prompt >= clen
                            and torch.equal(ids_cpu[:, :clen], rec["ids"][:, :clen])
                            and -(self.mtp_window + 1) <= overshoot <= 8
                            and (not self._hybrid or overshoot <= 0)
                            and clen >= wb):
                        # strict extension -> reuse (trim uncommitted drafts)
                        start = min(cpos, clen)
                        if cpos > clen:
                            pg.mtp_set_seq_len_row(r, clen)
                        reuse = True
                        kind = "cold restore"
                    elif (has_snap and boundary > 0
                            and (pg.restore_prompt_gdn_row(r, boundary)
                                 if self._hybrid
                                 else pg.restore_prompt_ring_row(r, boundary))):
                        # Thought-stripped / re-rendered assistant turn: rewind to the
                        # boundary snapshot, then prefill only the re-rendered tail.
                        # Hybrid: the GDN snapshot restores the recurrent state AT the
                        # boundary; the prompt must share the cached prefix up to it
                        # (no truncation below the snapshot is possible). SWA: truncate
                        # to the TRUE shared prefix inside the restored ring.
                        wb_now = pg.cache.window_begs[r]
                        target = min(match_len, boundary)
                        if self._hybrid:
                            if target >= boundary:
                                start = boundary
                                restored = True
                                kind = "cold restore + boundary rewind"
                            else:
                                pg.mtp_reset_row(r)
                                start = 0
                                kind = "cold restore (reset)"
                        elif max(0, target - sw) >= wb_now:
                            # The restored ring covers [wb_now, boundary]. Generating at
                            # `target` attends the SWA window [max(0, target - sw), target]
                            # (lower bound clamps at 0), so the ring must cover that whole
                            # span -- not just target >= wb_now. A re-render diverging well
                            # before the boundary leaves [target - sw, wb_now) MISSING ->
                            # reset + re-prefill.
                            if target < boundary:
                                pg.truncate_row(r, target)
                            start = target
                            restored = True
                            kind = "cold restore + boundary rewind"
                        else:
                            pg.mtp_reset_row(r)
                            start = 0
                            kind = "cold restore (reset)"
                    elif not self._hybrid and max(0, match_len - sw) >= wb:
                        # No snapshot rewind: truncate to the shared prefix inside the
                        # final live ring. Require the ring to cover the SWA window at
                        # match_len ([match_len - sw, match_len]); otherwise the lower
                        # window portion is stale/missing -> reset + re-prefill.
                        pg.truncate_row(r, match_len)
                        start = match_len
                        kind = "cold restore (partial prefix)"
                    else:
                        pg.mtp_reset_row(r)
                        start = 0
                        kind = "cold restore (reset)"
                    slot.hits += 1
                    restored_pos = cpos
                    dt = (time.perf_counter() - t0) * 1000
                    if n_prompt <= start:
                        # Exact-match last-token rewrite: land the row AT start
                        # (prefill appends at seq_lens[r]); below the ring origin
                        # falls back to a full reset. crash.txt CRASH 1 off-by-one.
                        # Hybrid: the one-token rewind has no staging -> full reset.
                        if self._hybrid:
                            pg.mtp_reset_row(r)
                            start = 0
                        else:
                            start -= 1
                            if max(0, start - sw) >= pg.cache.window_begs[r]:
                                pg.truncate_row(r, start)
                            else:
                                pg.mtp_reset_row(r)
                                start = 0
                    if start > 0 and start - 1 < self._mtp_seed_floor(r):
                        # EAGLE append seed below the imported history floor
                        # (deep truncate / partial prefix): full re-prefill.
                        pg.mtp_reset_row(r)
                        start = 0
                        kind = "cold restore (eagle seed unavailable)"
                    if start == 0:
                        # Cold restore degenerated to a FULL re-prefill of a known
                        # lineage; the row was already reset above, so the snapshot
                        # no longer describes live K/V. Fields FIRST (log lines truncate).
                        xlogger.info(
                            f"[pcache-cold-reset] match={match_len} boundary={boundary} "
                            f"sw={sw} wb={pg.cache.window_begs[r]} pos={cpos} "
                            f"snap={has_snap} n_prompt={n_prompt} kind={kind}")
                        slot.cache_valid = False
                        slot.cached_ids = None
                        self._reprocess_gate(n_prompt, kind, job=job)
                    prefill_ids = ids_cpu[:, start:]
                    cold_restored = True
                    self._cold_store.n_restore += 1
                    xlogger.info(
                        f"MP MTP prompt cache {kind} (slot {r}): restored {restored_pos} "
                        f"tok from {rec.get('tier', 'ram').upper()} in {dt:.0f} ms, "
                        f"prefilling {n_prompt - start} new"
                    )
                except Exception as e:
                    # Failure-soft: drop the entry and re-prefill from scratch. The
                    # job never fails because of the offload system.
                    xlogger.warning(
                        f"[prompt-offload] cold restore slot {r} failed "
                        f"({type(e).__name__}: {e}); dropping entry, full re-prefill"
                    )
                    try:
                        self._cold_store.drop(rec["id"], "restore failed")
                    except Exception:
                        pass
                    pg.mtp_reset_row(r)
                    start = 0
                    prefill_ids = ids_cpu
                    slot.cache_valid = False
                    slot.cached_ids = None
                    self._reprocess_gate(n_prompt, "cold restore failed", job=job)
            else:
                # ANY full from-scratch prefill over the cap is blocked (brand-new
                # prompts included). Gate BEFORE any mutation so a corrected retry
                # still reuses a live lineage. The EXL2_PROMPT_REUSE=0 A/B forces a
                # full re-prefill every turn by design -> exempt it from the strike.
                if not _reuse_off:
                    self._reprocess_gate(n_prompt, why, job=job)
                self._offload_slot(slot, r)
                pg.mtp_reset_row(r)
                start = 0
        slot.last_used = time.monotonic()
        slot.cached_tokens = start
        slot.job = job
        # Publish this job's vision embeddings (if any) on every rank before prefill.
        self._mm_add(job)
        # Adapter identity for this row (§13): set AFTER the reuse/reset/clone/restore
        # decision (reset_row zeroes it; clone/restore carry the same-identity source
        # lid). Prefill + decode LoRA masks derive from it on every rank.
        pg.set_row_lora(r, job_lid)
        slot.cached_lora = job_lid
        slot.cached_salt = job_salt

        # Reprocess-abuse strike: a LONG prompt fully re-prefilled from scratch (no
        # reuse/restore/clone/cold-restore). Re-rendered last replies take the partial
        # paths above and never strike. Repeated strikes deprioritize future repeats of
        # the same fingerprint (see _pq_tag/_pq_key).
        # Exempt long-common-prefix re-renders: in pool (paged) mode the partial-prefix
        # rewind is disabled, so a legitimate tail re-render / regenerated turn that
        # diverges below the prompt boundary (volatile per-call KB/sandbox notes, edited
        # last reply) full-re-prefills even though it shares most of the lineage. That is
        # not cache-dodging abuse -- only near-from-scratch prompts (small shared prefix)
        # strike.
        if (self.priority_queue and getattr(job, "_pq_fp", None) is not None
                and not getattr(job, "aux_pass", False)
                and start == 0 and not reuse and not restored and not cloned
                and not cold_restored and n_prompt >= self.reprocess_min_tokens
                and getattr(job, "_pq_common", 0) < self.reprocess_min_tokens):
            _now = time.monotonic()
            _hist = self._reprocess_hits.setdefault(job._pq_fp, [])
            _hist.append(_now)
            _hist[:] = [t for t in _hist if _now - t <= self.reprocess_window_s]
            if len(_hist) >= self.reprocess_strikes:
                xlogger.info(
                    f"Priority scheduler: reprocess strike {len(_hist)} on long prompt "
                    f"({n_prompt} tok, full re-prefill) — repeats deprioritized + held"
                )

        time_start = time.perf_counter()
        pg.abort_flag.clear()
        self._prefilling_job = job
        # Absolute position this job's suffix prefill starts at (0 fresh) -- the
        # built-in drafter appends its own row KV there on reuse/clone/restore.
        _prefill_p0 = pg.cache.seq_lens[r]
        chunk_size = max(256, pg.config.max_input_len)
        # Consolidated prefill phase (DEFAULT): prefill runs full chunks with NO
        # decode rounds between steps -- active slots pause until the phase ends,
        # then resume at full speed. The old 512-token interleave gave active slots
        # a round only every ~0.5-0.8 s (~3-5 t/s) for the WHOLE prefill, and the
        # per-step regime switches slowed prefill itself; with several large prompts
        # queued it destroyed decode throughput for minutes (user order 2026-12-03).
        # Legacy opt-in: EXL2_PREFILL_DECODE_INTERLEAVE=<tokens> caps the prefill step
        # and runs a decode round after each step. Safe because the INT8 attention
        # dispatch checks staging PER BATCH ROW (attn.py) -- a decode/verify round for
        # non-prefilling rows reads INT8 primary even while another row prefills (the
        # old global staging check routed it to stale fp16 staging -> degeneration).
        # Step never exceeds chunk_size (SWA ring cap).
        interleave = int(os.environ.get("EXL2_PREFILL_DECODE_INTERLEAVE", "0"))
        # Decode guard (DEFAULT ON): the consolidated phase otherwise runs a job's
        # ENTIRE prefill back-to-back with no decode round, freezing every active
        # stream for the whole prefill (a 100k prompt = ~100s) -- trivially abused by
        # flooding long prompts. The guard runs ONE batched decode round after each
        # FULL chunk whenever other slots are generating, so no stream pauses for more
        # than a single chunk (~1s) and resumes full speed when prefill ends. Unlike the
        # legacy interleave it does NOT shrink the prefill step (full chunk_size keeps
        # prefill efficient); the cost is one decode round per chunk (~few % prefill).
        # EXL2_PREFILL_DECODE_GUARD=0 restores the pure consolidated freeze.
        decode_guard = os.environ.get("EXL2_PREFILL_DECODE_GUARD", "1") != "0"
        # Read once per admission (not per prefill chunk): the preemption block
        # below runs after every chunk of a long prompt.
        _sched_debug = os.environ.get("EXL2_SCHED_DEBUG", "0") == "1"
        # DFlash draft context tracks the target cache position per row. Same-slot
        # reuse/restore/partial keeps the aux-fed context (trim to the prefill start);
        # cross-slot clone / cold restore cannot co-restore it -> full re-prefill from 0.
        if getattr(driver.drafter, "is_dflash", False):
            if reuse or restored or partial:
                driver.drafter.trim_row(r, start)
            else:
                driver.drafter.reset_row(r)
                if start != 0:
                    pg.mtp_set_seq_len_row(r, 0)
                    start = 0
                    prefill_ids = ids_cpu
        n = prefill_ids.shape[-1]
        pos = 0
        logits = state = None
        aborted = False
        # Built-in MTP keeps its own draft KV: capture the target's per-position
        # states over the prompt to prefill the drafter's row at begin_row.
        _builtin = hasattr(driver.drafter, "prefill_target_row")
        _full_states = []
        # DFlash conditions on the target's per-row AUX taps: capture them over the
        # prompt (serial per-row prefill) to feed the drafter's row at begin_row.
        _dflash = getattr(driver.drafter, "is_dflash", False)
        _aux_parts = []
        if n > chunk_size:
            xlogger.info(
                f"MP batch prefill slot {r}: {n} tokens in {chunk_size}-token chunks "
                f"(the per-chunk [prefill] trace resets its denominator each call; "
                f"this counter is the cumulative progress)"
            )
        # BATCHED PREFILL: defer the chunk loop + arming to the scheduler's lockstep
        # batched driver. The prompt-cache decision above already ran (reuse/restore/
        # clone/cold/reset set seq_lens[r] + prefill_ids). Record the plan and return;
        # _batched_prefill opens staging, prefills all rows together, and arms each.
        # DFlash takes the serial per-row path (its aux taps are captured per row).
        if batch_ctx is not None and not _dflash:
            batch_ctx.append({
                "job": job, "slot": slot, "r": r, "prefill_ids": prefill_ids,
                "n": n, "n_prompt": n_prompt, "p0": _prefill_p0,
                "time_start": time_start, "pos": 0,
                "logits": None, "state": None, "aborted": False,
            })
            return
        # INT8-primary KV: open the fp16 prefill staging for this row on every
        # rank. Each chunk quantizes into the INT8 primary as it lands, so decode
        # rounds (legacy interleave, or after the phase) read consistent INT8; the
        # staging is freed in the finally (also on abort). No-op when INT8 KV is off.
        pg.prefill_staging_begin(r, pg.cache.seq_lens[r] + n)
        try:
            while pos < n:
                if job.abort_event.is_set():
                    aborted = True
                    break
                # Finer prefill steps while other slots generate, so the decode round
                # below runs often enough to keep their Gen T/S live (see interleave).
                step = chunk_size
                if interleave > 0 and any(s.active for s in slots):
                    step = max(256, min(chunk_size, interleave))
                end = min(pos + step, n)
                if _dflash:
                    lg, st, aux_chunk = pg.forward_state_row(
                        r, prefill_ids[:, pos:end], last_id_only=True,
                        return_row_aux=True)
                    _aux_parts.append(aux_chunk)
                    if end == n:
                        logits, state = lg, st
                elif _builtin:
                    lg, rs = pg.forward_row_states(r, prefill_ids[:, pos:end])
                    _full_states.append(rs)
                    if end == n:
                        logits, state = lg, rs[:, -1:, :]
                elif end == n:
                    logits, state = pg.forward_state_row(
                        r, prefill_ids[:, pos:end], last_id_only=True)
                else:
                    pg.forward_row(r, prefill_ids[:, pos:end],
                                   last_id_only=True, preprocess_only=True)
                pos = end
                if n > chunk_size:
                    xlogger.info(f"MP batch prefill slot {r}: {pos}/{n} ({100 * pos // n}%)")
                if job.abort_event.is_set():
                    aborted = True
                    break
                # Legacy opt-in interleave only (default 0 = consolidated phase:
                # active slots pause until the whole prefill phase ends).
                if interleave > 0 and any(s.active for s in slots):
                    self._batch_decode_round_safe(slots, driver)
                # Decode guard: keep active streams alive during a long consolidated
                # prefill -- one batched round per full chunk (no step shrink). The
                # prefilling row is not active yet, so this rounds the OTHER slots.
                elif (decode_guard and interleave == 0 and pos < n
                        and any(s.active for s in slots)):
                    self._batch_decode_round_safe(slots, driver)
                # Priority preemption (opt-in priority_preempt): admit newly arrived
                # SHORT jobs between chunks of a long prefill. Single-chunk jobs only,
                # nested admission without further preemption; _prefilling_job
                # saved/restored. A slot is free only if it holds NO job: the prefilling
                # slot itself has active=False (set only at begin_row) but job!=None --
                # admitting into it would reset the row under the running prefill and
                # desync the batch driver ("recommit: invalid position").
                if self.priority_queue and self.priority_preempt and pending is not None:
                    import queue as _tq
                    while True:
                        try:
                            item = self._bq.get_nowait()
                        except _tq.Empty:
                            break
                        if item is None:
                            self._bq.put(None)
                            break
                        self._pq_tag(item)
                        pending.append(item)
                    if pending:
                        _now = time.monotonic()
                        pending.sort(key=lambda j, _now=_now: self._pq_key(j, _now))
                        for j2 in pending:
                            if not hasattr(j2, "_fork_eligible"):
                                j2._fork_eligible = self._mp_mtp_eligible(j2)
                        for j2 in [j for j in pending
                                   if getattr(j, "_fork_eligible", False)
                                   and j.input_ids.shape[-1] <= chunk_size
                                   and not self._pq_held(j)]:
                            free2 = [i for i, s in enumerate(slots)
                                     if not s.active and s.job is None]
                            if not free2:
                                break
                            r2 = self._choose_slot(slots, free2, j2)
                            if not _pending_discard(pending, j2):
                                continue
                            if j2.cancelled:
                                continue
                            prev_pref = self._prefilling_job
                            if _sched_debug:
                                xlogger.info(
                                    f"[sched] PREEMPT admit {getattr(j2, 'request_id', '?')}:"
                                    f"{j2.input_ids.shape[-1]}tok into slot {r2} mid-prefill of "
                                    f"{getattr(prev_pref, 'request_id', '?')}"
                                )
                            try:
                                self._admit_job(j2, slots[r2], r2, driver, slots, None)
                            except Exception as e:
                                if slots[r2].job in (None, j2):
                                    slots[r2].active = False
                                    slots[r2].job = None
                                    slots[r2].cache_valid = False
                                self._put(j2, e)
                            finally:
                                self._prefilling_job = prev_pref
        finally:
            self._prefilling_job = None
            pg.abort_flag.clear()
            pg.prefill_staging_end(r)
        time_prefill = time.perf_counter() - time_start
        # _aux_parts holds one (chunk_rows, feat) aux block per prefill chunk
        # (_join_aux returns 2-D rows x feature). Stack the chunks along the ROW
        # axis (dim 0); dim 1 concatenated features and crashed on multi-chunk
        # prompts (chunk row counts differ, e.g. 2048 vs the 1551 final chunk).
        self._arm_row(job, slot, r, driver, logits, state, n_prompt,
                      time_start, time_prefill, _full_states, _prefill_p0, aborted,
                      aux=torch.cat(_aux_parts, dim=0) if _aux_parts else None)

    def _arm_row(self, job, slot, r, driver, logits, state, n_prompt,
                 time_start, time_prefill, _full_states, _prefill_p0, aborted,
                 aux=None):
        """Post-prefill: bound max_tokens, snapshot the prompt boundary, arm the MTP
        row. Shared by the serial _admit_job chunk loop and the batched prefill driver."""
        pg = self.tp_group
        if aborted or logits is None:
            slot.cache_valid = False
            slot.job = None
            self._finish(job, "abort", 0, "", time_start, time_prefill, time_start)
            return
        # Bound generation by cache depth (verify writes W extra rows past position).
        depth = self._job_depth(job)
        cap = max(0, depth - n_prompt - self.mtp_window)
        if job.max_new_tokens > cap:
            xlogger.info(
                f"MP batch slot {r}: capping max_new_tokens {job.max_new_tokens} -> "
                f"{cap} (cache depth {depth}, prompt {n_prompt}, verify headroom "
                f"{self.mtp_window})"
            )
            job.max_new_tokens = cap
        # ALWAYS snapshot the hot ring + set the boundary, at any prompt length:
        # this is what enables the boundary-restore the append-only chat contract
        # relies on (thinking-on chats strip the thought channel on re-render and
        # diverge at the boundary from turn 1, even when short). EXL2_PCACHE_SAVE_MIN
        # gates only the COLD RAM/disk tier (_maybe_offload_slot), not this snapshot.
        pg.snapshot_prompt_ring_row(r)
        slot.prompt_boundary = n_prompt
        st = _BatchJobState(job, time_start, time_prefill)
        slot.state = st
        ban = list(st.stop_tokens) if job.min_new_tokens > 0 else None
        driver.begin_row(r, job.input_ids, logits, state,
                         settings=job.gen_settings, tokenizer=self.tokenizer,
                         seq_ids=st.seq_ids, ban_tokens=ban,
                         full_states=torch.cat(_full_states, dim=1) if _full_states else None,
                         prefill_start=_prefill_p0,
                         filters=job.filters or None,
                         top_k=job.return_top_tokens or 0,
                         aux=aux, aux_p0=_prefill_p0)
        slot.active = True

    def _batched_prefill(self, plans, slots, driver):
        """Lockstep BATCHED PREFILL over deferred admission plans (B>1).

        Full chunks (remaining >= chunk_size) for all still-active rows run in ONE
        eager batched forward (amortized collectives + bigger GEMMs, no padding ->
        exact per-row ring shift). A row whose tail is shorter than a chunk leaves the
        batch and prefills that tail through the verified serial B=1 row path (exact
        logits/state, no pad KV). The decode guard runs a batched round for OTHER
        active slots between batched chunks. Each row is armed via _arm_row on finish.
        """
        pg = self.tp_group
        chunk_size = max(256, pg.config.max_input_len)
        decode_guard = os.environ.get("EXL2_PREFILL_DECODE_GUARD", "1") != "0"
        # Whole-cache (batch-width) fp16 staging so the batched attention reads a
        # populated full-cache KV (per-row lazy staging leaves key_states[i] None at
        # B>1). Depth = the deepest row frontier this batch will reach.
        _need = max(pg.cache.seq_lens[p["r"]] + p["n"] for p in plans)
        pg.prefill_staging_begin_batch(_need, rows=[p["r"] for p in plans])
        active = list(plans)

        def _abort(p):
            self._arm_row(p["job"], p["slot"], p["r"], driver, None, None,
                          p["n_prompt"], p["time_start"],
                          time.perf_counter() - p["time_start"], [], p["p0"], True)

        def _serial_tail(p):
            # Verified B=1 path for the sub-chunk tail: exact ring shift + logits/state.
            r = p["r"]
            tail = p["prefill_ids"][:, p["pos"]:]
            self._prefilling_job = p["job"]
            lg, st = pg.forward_state_row(r, tail, last_id_only=True)
            # forward_state_row runs the scalar forward, whose forward_chunk already
            # advances seq_lens[r] by the tail (unlike the caller-owned batched path).
            # Adding it again double-counts the frontier: the SWA page table was grown
            # to past+tail, so the prompt-boundary snapshot gathers past the table end
            # (table[lp] IndexError) whenever the ring is not yet full.
            p["pos"] = p["n"]
            self._arm_row(p["job"], p["slot"], r, driver, lg, st, p["n_prompt"],
                          p["time_start"], time.perf_counter() - p["time_start"],
                          [], p["p0"], p["job"].abort_event.is_set())

        try:
            while active:
                keep = []
                for p in active:
                    if p["job"].abort_event.is_set():
                        _abort(p)
                    else:
                        keep.append(p)
                active = keep
                if not active:
                    break
                full = [p for p in active if p["n"] - p["pos"] >= chunk_size]
                short = [p for p in active if p["n"] - p["pos"] < chunk_size]
                # Sub-chunk tails: serial B=1 (exact), arm immediately.
                for p in short:
                    if p["job"].abort_event.is_set():
                        _abort(p)
                    else:
                        _serial_tail(p)
                if not full:
                    active = []
                    break
                # One lockstep batched full chunk for every full row (no padding).
                B = len(full)
                ids = torch.stack([p["prefill_ids"][0, p["pos"]:p["pos"] + chunk_size]
                                   for p in full], dim=0)
                seq_lens = [pg.cache.seq_lens[p["r"]] for p in full]
                wbs = [pg.cache.window_begs[p["r"]] for p in full]
                rmap = [p["r"] for p in full]
                self._prefilling_job = full[0]["job"]
                pg.forward_prefill_batch(ids, seq_lens, wbs, rmap,
                                         return_row_states=False,
                                         preprocess_only=True, last_id_only=True)
                for b, p in enumerate(full):
                    pg.cache.seq_lens[p["r"]] = seq_lens[b] + chunk_size
                    p["pos"] += chunk_size
                if decode_guard and any(s.active for s in slots):
                    self._batch_decode_round_safe(slots, driver)
                active = full
        finally:
            self._prefilling_job = None
            pg.abort_flag.clear()
            pg.prefill_staging_end_batch()

    def _batch_decode_round(self, slots, driver):
        for i, s in enumerate(slots):
            if s.active and s.job.abort_event.is_set():
                flush = s.state.pending_text(self.tokenizer)
                self._finish_slot(slots, i, driver, "abort", extra_text=flush)
        # Depth guard (belt-and-suspenders over the admission cap): a round at position
        # pos writes through pos-1+W, so pos+W must stay inside the cache. Covers any
        # path that moves a row's position outside the driver (restore/recommit).
        depth = self.tp_group.cache.max_seq_len
        for i, s in enumerate(slots):
            if s.active and self.tp_group.cache.seq_lens[i] + self.mtp_window > depth:
                flush = s.state.pending_text(self.tokenizer)
                self._finish_slot(slots, i, driver, "max_new_tokens", extra_text=flush)
        active = [i for i, s in enumerate(slots) if s.active]
        if not active:
            return 0
        settings_map = {i: slots[i].job.gen_settings for i in active}
        seq_ids_map = {i: slots[i].state.seq_ids for i in active}
        ban_map = {
            i: (list(slots[i].state.stop_tokens)
                if slots[i].state.new_tokens < slots[i].job.min_new_tokens else None)
            for i in active
        }
        # Per-row min_new_tokens ban lift: the EOS ban applies only to the first
        # (min_new_tokens - new_tokens) verify positions, then lifts mid-window. The
        # driver masks per position so speculative accept stays distribution-exact.
        ban_lift_map = {
            i: max(0, slots[i].job.min_new_tokens - slots[i].state.new_tokens)
            for i in active
        }
        # Grammar/schema filters per row. The driver applies them as a logit mask and
        # advances their state with each accepted token, so filtered rows stay on the
        # speculative MTP path instead of falling back to plain MP decoding.
        filter_map = {
            i: (slots[i].job.filters or None) for i in active
        }
        # Logprobs requests only: per-row top-k reporting from the accept walk
        # (the distribution each emitted token was decided from). Rows without
        # logprobs keep the exact legacy path -- no extra compute.
        top_k_map = {
            i: slots[i].job.return_top_tokens for i in active
            if getattr(slots[i].job, "return_top_tokens", 0)
        }
        res = driver.step_batch(active, settings_map, self.tokenizer,
                                seq_ids_map, ban_map, filter_map,
                                top_k_map=top_k_map or None, ban_lift_map=ban_lift_map)
        if top_k_map:
            toks, tops = res
        else:
            toks, tops = res, None
        # Bursts (m_acc+1 tokens per refreshed row): consume in order; a stop/max
        # finish mid-burst deactivates the slot and discards the tail (the same
        # truncation the old one-token loop applied at round boundaries).
        emitted = 0
        for i in active:
            burst = toks.get(i, ())
            tlist = tops.get(i) if tops is not None else None
            for j, tok in enumerate(burst):
                if not slots[i].active:
                    break
                top = tlist[j] if tlist is not None and j < len(tlist) else None
                self._consume_token(slots, i, driver, tok, top=top)
                emitted += 1
        return emitted

    def _consume_token(self, slots, r, driver, tok, top=None):
        """One emitted token for slot r -- the sequential MTP token loop body, scoped
        to the job's own state (stop conditions, text matching, streaming chunks).
        top: optional ((1,1,k) ids, (1,1,k) probs, selected prob) from the driver's
        accept walk for logprobs requests (None = no reporting / forced token)."""
        slot = slots[r]
        job = slot.job
        st = slot.state
        st.all_ids.append(tok)
        st.new_tokens += 1
        st.seq_ids = torch.cat(
            [st.seq_ids, torch.tensor([[tok]], dtype=torch.long)], dim=-1)

        if tok in st.stop_tokens:
            if st.new_tokens > job.min_new_tokens:
                flush = st.pending_text(self.tokenizer)
                self._finish_slot(slots, r, driver, "stop_token",
                                  stop_token=tok, extra_text=flush)
                return
            # Below min_new_tokens: consume but don't emit the stop token.
        else:
            st.gen_ids.append(tok)
            # Trailing incomplete-UTF-8 hold, same as the scalar path: never
            # consume a partial-character U+FFFD into st.emitted (it would break
            # the prefix check forever once the character completes).
            full = st.decode_full(self.tokenizer).rstrip("\ufffd")
            if full.startswith(st.emitted):
                emit_text, matched, hold = st.matcher.feed(full[len(st.emitted):], full)
                if matched is not None:
                    self._finish_slot(slots, r, driver, "stop_string",
                                      stop_string=matched, extra_text=emit_text)
                    return
                if not hold and emit_text:
                    st.emitted += emit_text
                    chunk = {
                        "stage": "streaming",
                        "identifier": job.identifier,
                        "text": emit_text,
                        "token_ids": torch.tensor([[tok]], dtype=torch.long),
                        "eos": False,
                    }
                    if top is not None:
                        tt, tp, sel = top
                        chunk["top_k_tokens"] = tt
                        chunk["top_k_probs"] = tp
                        chunk["token_probs"] = torch.tensor([[sel]], dtype=torch.float)
                    self._put(job, chunk)

        if st.new_tokens >= job.max_new_tokens:
            flush = st.pending_text(self.tokenizer)
            self._finish_slot(slots, r, driver, "max_new_tokens", extra_text=flush)

    def _finish_slot(self, slots, r, driver, reason, stop_token=None,
                     stop_string=None, extra_text=""):
        slot = slots[r]
        job = slot.job
        st = slot.state
        driver.finish_row(r)
        # Record the slot's lineage: prompt + every consumed token + live cache
        # position. The next job admitted to this slot reuses it only on a strict
        # prefix extension (or prompt-boundary restore); otherwise the row resets.
        ids_cpu = job.input_ids.cpu()
        if st.all_ids:
            full = torch.cat(
                [ids_cpu, torch.tensor([st.all_ids], dtype=torch.long)], dim=-1)
        else:
            full = ids_cpu
        slot.cached_ids = full.contiguous()
        slot.cached_pos = self._hybrid_trim_overshoot(r, full.shape[-1])
        slot.cache_valid = True
        slot.last_used = time.monotonic()
        slot.active = False
        slot.job = None
        slot.state = None
        self._finish(
            job, reason, st.new_tokens, st.emitted + extra_text,
            st.time_start, st.time_prefill, st.time_gen_start,
            stop_token=stop_token, stop_string=stop_string,
            extra_text=extra_text, cached_tokens=slot.cached_tokens,
        )

    def _finish(
        self,
        job,
        reason: str,
        new_tokens: int,
        full_text: str,
        time_start: float,
        time_prefill: float,
        time_gen_start: float,
        stop_token: Optional[int] = None,
        stop_string: Optional[str] = None,
        extra_text: str = "",
        extra_ids: Optional[torch.Tensor] = None,
        cached_tokens: int = 0,
    ):
        # Capacity frees the moment the eos result is queued (see _busy_count).
        job._finished = True
        self._mm_remove(job)
        result = {
            "stage": "streaming",
            "identifier": job.identifier,
            "text": extra_text,
            "token_ids": extra_ids if extra_ids is not None else torch.empty((1, 0), dtype=torch.long),
            "eos": True,
            "eos_reason": reason,
            "full_completion": full_text,
            "new_tokens": new_tokens,
            "prompt_tokens": job.input_ids.shape[-1],
            "cached_tokens": cached_tokens,
            "time_enqueued": time_start - job.time_enqueue,
            "time_prefill": time_prefill,
            "time_generate": time.perf_counter() - time_gen_start,
        }
        if reason == "stop_token" and stop_token is not None:
            result["eos_triggering_token_id"] = stop_token
            result["eos_triggering_token_str"] = self.tokenizer.get_id_to_piece_list(True)[stop_token]
        if reason == "stop_string" and stop_string is not None:
            result["eos_triggering_string"] = stop_string
        # Why each reply ended -- distinguishes a natural EOS / stop-string / token
        # cap from a cancel/abort when triaging "stopped before it finished".
        # Opt-in (EXL2_LOG_FINISH_REASON=1) so steady serving isn't spammed.
        if os.environ.get("EXL2_LOG_FINISH_REASON", "0") == "1":
            _why = f"reason={reason}"
            if reason == "stop_token" and stop_token is not None:
                _why += f" token={stop_token} ({result.get('eos_triggering_token_str', '')!r})"
            elif reason == "stop_string" and stop_string is not None:
                _why += f" string={stop_string!r}"
            xlogger.info(
                f"Finish (ID: {job.identifier}): {new_tokens} new tokens, {_why}")
        self._put(job, result)


class ExLlamaV2ForkJobAsync:
    """
    Async job for ExLlamaV2ForkGeneratorAsync. Accepts the same kwargs as
    ExLlamaV2DynamicJobAsync so the container can use either interchangeably.
    """

    def __init__(
        self,
        generator: ExLlamaV2ForkGeneratorAsync,
        input_ids,
        max_new_tokens: int = 16,
        min_new_tokens: int = 0,
        gen_settings: Optional[ExLlamaV2Sampler.Settings] = None,
        stop_conditions: Optional[list] = None,
        decode_special_tokens: bool = True,
        filters: Optional[List[ExLlamaV2Filter]] = None,
        filter_prefer_eos: bool = False,
        return_probs: bool = False,
        return_top_tokens: int = 0,
        return_logits: bool = False,
        banned_strings: Optional[List[str]] = None,
        token_healing: bool = False,
        identifier: Optional[str] = None,
        embeddings=None,
        **kwargs,
    ):
        if isinstance(input_ids, (list, tuple)):
            if len(input_ids) > 1:
                raise ValueError("CFG is not supported by the fork TP/MTP paths")
            input_ids = input_ids[0]
        # Multimodal (vision) indexed embeddings: published on every rank's model at
        # admission (see _mm_add) so all prefill paths inject the image soft tokens.
        self.embeddings = list(embeddings) if embeddings else []
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[0] != 1:
            raise ValueError("Fork TP/MTP paths support batch size 1 only")

        self.generator = generator
        self.input_ids = input_ids
        self.max_new_tokens = max_new_tokens
        self.min_new_tokens = min_new_tokens
        self.gen_settings = gen_settings or ExLlamaV2Sampler.Settings()
        self.stop_conditions = stop_conditions or []
        self.decode_special_tokens = decode_special_tokens
        self.filters = filters
        self.filter_prefer_eos = filter_prefer_eos
        self.return_probs = return_probs
        self.return_top_tokens = return_top_tokens
        self.return_logits = return_logits
        self.banned_strings = banned_strings
        self.token_healing = token_healing
        self.identifier = identifier
        # Adapter routing (theplan.md §13): 0 = base, else the loaded adapter's id.
        self.lora_id = int(kwargs.get("lora_id", 0) or 0)
        self.cache_salt = str(kwargs.get("cache_salt", "") or "")
        # Per-job full-reprocess cap (BeaverNet jobs only; 0 = global).
        self.max_reprocess_tokens = max(0, int(kwargs.get("max_reprocess_tokens", 0) or 0))
        # Per-job total-context cap (BeaverNet separate context limit, unified pool
        # only; 0 = main cache depth). Bounds prompt + generation so the lineage
        # draws no more than this many tokens of pages from the shared pool.
        self.max_context_tokens = max(0, int(kwargs.get("max_context_tokens", 0) or 0))
        # BeaverNet-routed request (current_source at creation): subject to the
        # BeaverNet-only inflight cap + local-reserve admission, never the reverse.
        self.is_beavernet = bool(kwargs.get("is_beavernet", False))
        # Best-effort auxiliary one-shot pass (/chat bookkeeping/choices/title/etc.):
        # exempt from reprocess-abuse strikes/hold — a bounded transcript re-render
        # every turn is by design, not cache-dodging abuse.
        self.aux_pass = bool(kwargs.get("aux_pass", False))

        self.queue: asyncio.Queue = asyncio.Queue()
        self.cancelled = False
        self.abort_event = threading.Event()
        self.time_enqueue = time.perf_counter()
        generator.enqueue(self)

    async def put_result(self, result):
        await self.queue.put(result)

    async def __aiter__(self):
        while True:
            if self.cancelled:
                break
            result = await self.queue.get()
            if isinstance(result, Exception):
                raise result
            yield result
            if result["eos"]:
                break

    async def cancel(self):
        self.cancelled = True
        self.generator._signal_abort(self)
        self.queue.put_nowait(
            {
                "stage": "streaming",
                "identifier": self.identifier,
                "text": "",
                "token_ids": torch.empty((1, 0), dtype=torch.long),
                "eos": True,
                "eos_reason": "cancelled",
            }
        )
