"""The model container class for ExLlamaV2 models."""

import asyncio
import gc
import json
import math
import os
import pathlib
import time
import torch
from exllamav2 import (
    ExLlamaV2,
    ExLlamaV2Config,
    ExLlamaV2CacheBase,
    ExLlamaV2Cache,
    ExLlamaV2Cache_Q4,
    ExLlamaV2Cache_Q6,
    ExLlamaV2Cache_Q8,
    ExLlamaV2Cache_TP,
    ExLlamaV2Tokenizer,
    ExLlamaV2Lora,
    ExLlamaV2VisionTower,
)
from exllamav2.generator import (
    ExLlamaV2Sampler,
    ExLlamaV2DynamicGeneratorAsync,
    ExLlamaV2DynamicJobAsync,
)
from itertools import zip_longest
from typing import Dict, List, Optional

from backends.base_model_container import BaseModelContainer
from backends.exllamav2.fork_generator import (
    ExLlamaV2ForkGeneratorAsync,
    ExLlamaV2ForkJobAsync,
)
from backends.exllamav2.grammar import (
    ExLlamaV2Grammar,
    clear_grammar_func_cache,
    make_thought_gate,
)
from backends.exllamav2.utils import exllama_disabled_flash_attn
from backends.exllamav2.vision import clear_image_embedding_cache
from common.concurrency import iterate_in_threadpool
from common.gen_logging import (
    log_generation_params,
    log_metrics,
    log_prompt,
    log_response,
)
from common.errors import (
    ContextLengthExceededError,
    FullReprocessExceededError,
    GrammarTooComplexError,
)
from common.logger import xlogger
from common.hardware import hardware_supports_flash_attn
from common.health import HealthManager
from common.multimodal import MultimodalEmbeddingWrapper
from common.networking import DisconnectHandler
from common.optional_dependencies import check_package_version
from common.sampling import BaseSamplerRequest
from common.templating import PromptTemplate, find_prompt_template
from common.transformers_utils import HFModel
from common.utils import calculate_rope_alpha, coalesce, unwrap
from endpoints.core.types.model import ModelCard, ModelCardParameters
from endpoints.OAI.types.chat_completion import ChatCompletionLogprob, ChatCompletionLogprobLeaf
from endpoints.OAI.utils.tools import is_supported_format

# Off-loop grammar build timeout (BUG 123). Generous for real tool-calling
# schemas (simple ones compile in ~0.25 s); bounds pathological compiles so a
# single request cannot hold a worker thread forever without an error.
_GRAMMAR_BUILD_TIMEOUT_S = float(os.environ.get("TABBY_GRAMMAR_BUILD_TIMEOUT", "20"))

# ReadyArt exllamav2 fork extensions (SWA cache, TP process group, MTP drafter).
# Guarded so the container keeps working with upstream exllamav2 installs.
try:
    from exllamav2.cache import ExLlamaV2Cache_SWA
except ImportError:
    ExLlamaV2Cache_SWA = None

try:
    from exllamav2.cache import ExLlamaV2Cache_Hybrid
except ImportError:
    ExLlamaV2Cache_Hybrid = None

try:
    from exllamav2.cache import ExLlamaV2Cache_Qwen4Exp
except ImportError:
    ExLlamaV2Cache_Qwen4Exp = None

try:
    from exllamav2.cache import ExLlamaV2Cache_Nemo
except ImportError:
    ExLlamaV2Cache_Nemo = None

try:
    from exllamav2.mtp_qwen35 import Qwen35MTPDrafter
except ImportError:
    Qwen35MTPDrafter = None

try:
    from exllamav2.mtp_qwen4exp import Qwen4ExpMTPDrafter
except ImportError:
    Qwen4ExpMTPDrafter = None

try:
    from exllamav2.mtp_nemochonk import NemoChonkMTPDrafter
except ImportError:
    NemoChonkMTPDrafter = None

try:
    from exllamav2.mtp_builtin_mp import BuiltinMTPMPAdapter
except ImportError:
    BuiltinMTPMPAdapter = None

try:
    from exllamav2.mtp_drafter import Gemma4AssistantDrafter
    from exllamav2.tp_mp import TPProcessGroup
except ImportError:
    Gemma4AssistantDrafter = None
    TPProcessGroup = None

try:
    from exllamav2.dflash_drafter import DFlashDrafter
except ImportError:
    DFlashDrafter = None

try:
    from exllamav2.eagle_drafter import EagleMistralDrafter
except ImportError:
    EagleMistralDrafter = None


def _resolve_weight_mode(new_val, legacy_bool) -> str:
    """Resolve the fork's weight-precision options: the string option
    (head_weights / mtp_weights: f16/fp16/int8/int4) wins when set; otherwise
    the legacy bool (head_int8 / mtp_int8_weights) maps to int8."""
    if new_val is not None:
        v = str(new_val).lower()
        return "fp16" if v in ("f16", "fp16") else v
    return "int8" if legacy_bool else "fp16"


class ExllamaV2Container(BaseModelContainer):
    """The model container class for ExLlamaV2 models."""

    # Model directories
    model_dir: pathlib.Path = pathlib.Path("models")
    draft_model_dir: pathlib.Path = pathlib.Path("models")
    prompt_template: Optional[PromptTemplate] = None

    # HF model instance
    hf_model: HFModel

    # Exl2 vars
    config: Optional[ExLlamaV2Config] = None
    model: Optional[ExLlamaV2] = None
    cache: Optional[ExLlamaV2Cache] = None
    tokenizer: Optional[ExLlamaV2Tokenizer] = None
    generator: Optional[ExLlamaV2DynamicGeneratorAsync] = None
    prompt_template: Optional[PromptTemplate] = None
    paged: bool = True

    # Draft model vars
    use_draft_model: bool = False
    draft_config: Optional[ExLlamaV2Config] = None
    draft_model: Optional[ExLlamaV2] = None
    draft_cache: Optional[ExLlamaV2Cache] = None

    # Internal config vars
    cache_size: int = None
    cache_mode: str = "FP16"
    draft_cache_mode: str = "FP16"
    max_batch_size: Optional[int] = None
    prompt_cache_offload: bool = False
    prompt_cache_ram_limit_mb: int = 8192
    prompt_cache_disk_path: str = ""
    prompt_cache_disk_limit_mb: int = 102400
    prompt_cache_v2_metadata_path: str = ""
    prompt_cache_v2_data_path: str = ""
    prompt_cache_v2_limit_mb: int = 512000

    # GPU split vars
    gpu_split: List[float] = []
    draft_gpu_split: List[float] = []
    gpu_split_auto: bool = True
    autosplit_reserve: List[float] = [96 * 1024**2]
    use_tp: bool = False

    # ReadyArt fork vars (TP backends, MTP drafting, FlashInfer, CUDA graphs)
    tp_backend: str = "native"
    use_mtp: bool = False
    use_dflash: bool = False
    use_eagle: bool = False
    mtp_drafter: Optional[object] = None
    mtp_window: int = 6
    draft_device: int = 0
    tp_group: Optional[object] = None
    fork_mode: bool = False
    is_swa: bool = False
    is_gemma4: bool = False
    is_mistral3_5: bool = False
    use_flashinfer: bool = True

    # Vision vars
    use_vision: bool = False
    vision_model: Optional[ExLlamaV2VisionTower] = None

    # Load synchronization
    active_job_ids: Dict[str, Optional[ExLlamaV2DynamicJobAsync]] = {}
    loaded: bool = False
    load_lock: asyncio.Lock = asyncio.Lock()
    load_condition: asyncio.Condition = asyncio.Condition()

    @classmethod
    async def create(cls, model_directory: pathlib.Path, hf_model: HFModel, **kwargs):
        """
        Primary asynchronous initializer for model container.

        Kwargs are located in config_sample.yml
        """

        _hf = hf_model.hf_config
        _tok = hf_model.tokenizer_config
        _gen = hf_model.generation_config
        xlogger.debug(
            "Creating ExLlamaV2 model instance",
            {
                "kwargs": kwargs,
                "hf_config": _hf.model_dump(mode="json") if _hf else {},
                "tokenizer_config": _tok.model_dump(mode="json") if _tok else {},
                "generation_config": _gen.model_dump(mode="json") if _gen else {},
            },
        )

        # Create a new instance as a "fake self"
        self = cls()

        # Make sure ExllamaV2 is up to date
        check_package_version("exllamav2", "0.3.1")

        # Initialize config
        self.config = ExLlamaV2Config()
        self.model_dir = model_directory
        self.config.model_dir = str(model_directory.resolve())
        self.hf_model = hf_model
        # Original load kwargs: if a TP worker process dies, the dead group can
        # only be rebuilt through a full model reload (_recover_dead_tp_group).
        self._load_kwargs = dict(kwargs)
        self._tp_recovering = False

        # Make the max seq len 4096 before preparing the config
        # This is a better default than 2048
        self.config.max_seq_len = 4096

        self.config.prepare()

        # Check if the model arch is compatible with various exl2 features
        self.config.arch_compat_overrides()

        # Hybrid linear-attention backbone (Qwen3.5 / Qwen3.8): gated delta net +
        # full attention, needs the fork's hybrid cache. newplan.md P6 (experimental).
        self.is_hybrid = getattr(self.config, "hybrid_linear_attn", False)

        # Sliding-window attention (e.g. Gemma-4) needs the fork's SWA ring cache
        self.is_swa = getattr(self.config, "sliding_window", 0) > 0
        if self.is_swa and ExLlamaV2Cache_SWA is None:
            xlogger.warning(
                "This model uses sliding-window attention, which requires the "
                "ReadyArt exllamav2 fork (ExLlamaV2Cache_SWA). Long-context output "
                "may be incorrect with upstream exllamav2."
            )

        # FlashInfer is a hard requirement of the ReadyArt fork (>= 0.7.4) and is
        # always on; there is no disable switch. Reported on the model card only.
        self.use_flashinfer = True

        # Fork runtime knobs, read by the model/drafter/workers at load time
        os.environ["EXL2_TP_GRAPHS"] = "1" if unwrap(kwargs.get("tp_graphs"), True) else "0"
        os.environ["EXLLAMA_FLASHINFER_PLAN_CACHE"] = (
            "1" if unwrap(kwargs.get("flashinfer_plan_cache"), False) else "0"
        )

        # Set vision state and error if vision isn't supported on the current model
        self.use_vision = unwrap(kwargs.get("vision"), False)
        if self.use_vision and not self.config.vision_model_type:
            xlogger.warning(
                "The provided model does not have vision capabilities that are "
                "supported by ExllamaV2. Vision input is disabled."
            )
            self.use_vision = False

        # Prepare the draft model config if necessary
        draft_args = unwrap(kwargs.get("draft_model"), {})
        draft_model_name = draft_args.get("draft_model_name")
        draft_mode = unwrap(draft_args.get("draft_mode"), "model")
        self.draft_mode = draft_mode

        # Fork speculative drafting (ReadyArt fork): the Gemma-4 MTP assistant
        # (cross-attends to the target's K/V), a DFlash block-diffusion drafter
        # (conditions on target hidden states, drafts a whole block in one
        # parallel pass), or an EAGLE drafter (Mistral Medium 3.5 style: fc over
        # cat([embed, hidden]) + a few decoder layers, own KV, shifted EAGLE
        # pairing). All ride the same verify/accept round protocol.
        self.use_mtp = draft_mode in ("mtp", "dflash", "eagle")
        self.use_dflash = draft_mode == "dflash"
        self.use_eagle = draft_mode == "eagle"
        # Built-in MTP (Qwen3.5 / Qwen3.8, experimental): the drafter is a single
        # decoder layer shipped inside the target checkpoint (mtp.* tensors), so no
        # draft_model_name is needed. Rides the same verify/accept round protocol.
        self.use_builtin_mtp = False
        if self.use_mtp and not draft_model_name and \
                getattr(self.config.arch.lm, "builtin_mtp", False):
            self.use_builtin_mtp = True
            self._draft_window_cfg = draft_args.get("draft_num_tokens")
            # Built-in drafter feature knobs (same keys as the assistant branch):
            # sparse draft head + INT8/INT4 weight-only GEMVs + INT8 own-KV + draft graph.
            self._sparse_head_cfg = unwrap(draft_args.get("sparse_draft_head"), 0)
            _mtp_wmode = _resolve_weight_mode(
                draft_args.get("mtp_weights"),
                unwrap(draft_args.get("mtp_int8_weights"), False),
            )
            os.environ["EXL2_MTP_WEIGHTS"] = _mtp_wmode
            os.environ["EXL2_MTP_INT8_W"] = "1" if _mtp_wmode == "int8" else "0"
            # int4 GEMV v2 (16-weight stripes, m<=4): on by default for
            # int4 (the kernel falls back to v1 for m>4 / unaligned K);
            # an explicit mtp_int4_v2 overrides, and a launch-time flag
            # survives when neither is set.
            if draft_args.get("mtp_int4_v2") is not None:
                os.environ["EXL2_MTP_INT4_V2"] = (
                    "1" if unwrap(draft_args.get("mtp_int4_v2"), True) else "0"
                )
            elif _mtp_wmode == "int4":
                os.environ["EXL2_MTP_INT4_V2"] = "1"
            # Sparse-head subset precision override; only set when present so a
            # launch-time EXL2_SPARSE_WEIGHTS survives (unset = follow mtp_weights).
            _sw = draft_args.get("sparse_weights")
            if _sw is not None:
                os.environ["EXL2_SPARSE_WEIGHTS"] = str(_sw).strip().lower()
            os.environ["EXL2_MTP_INT8_KV"] = (
                "1" if unwrap(draft_args.get("mtp_int8_kv"), False) else "0"
            )
            os.environ["EXL2_MTP_DRAFT_GRAPH"] = (
                "1" if unwrap(draft_args.get("mtp_draft_graph"), True) else "0"
            )
            os.environ["EXL2_MTP_TP"] = (
                "1" if unwrap(draft_args.get("mtp_tp"), False) else "0"
            )
            xlogger.info(
                "Using the model's built-in MTP drafter (experimental, greedy decoding only)."
            )
        elif self.use_mtp:
            if not draft_model_name:
                raise ValueError(
                    "draft_mode 'mtp'/'dflash'/'eagle' requires draft_model_name "
                    "(e.g. google/gemma-4-31B-it-assistant, z-lab/gemma-4-31B-it-DFlash "
                    "or mistralai/Mistral-Medium-3.5-128B-EAGLE "
                    "downloaded into the draft model dir)"
                )
            if Gemma4AssistantDrafter is None:
                xlogger.warning(
                    "MTP drafting requires the ReadyArt exllamav2 fork "
                    "(exllamav2.mtp_drafter). Disabling MTP."
                )
                self.use_mtp = False
                self.use_dflash = False
            else:
                self.draft_model_dir = (
                    pathlib.Path(unwrap(draft_args.get("draft_model_dir"), "models"))
                    / draft_model_name
                )
                # Auto-detect DFlash checkpoints: their config.json carries a
                # dflash_config block. Routing an 'mtp' config at a DFlash model
                # would fail the assistant weight load, so route it correctly.
                _dcfg = self.draft_model_dir / "config.json"
                if not self.use_dflash and _dcfg.exists():
                    try:
                        with open(_dcfg, encoding="utf-8") as f:
                            self.use_dflash = "dflash_config" in json.load(f)
                        if self.use_dflash:
                            xlogger.info(
                                "Draft checkpoint is a DFlash model; "
                                "using the DFlash drafter."
                            )
                    except (OSError, ValueError):
                        pass
                # Auto-detect EAGLE checkpoints: Mistral-native format (params.json
                # + consolidated.safetensors, no HF config.json). Routing an 'mtp'
                # config at an EAGLE model would fail the assistant weight load.
                if not self.use_dflash and not self.use_eagle and \
                        (self.draft_model_dir / "params.json").exists() and \
                        (self.draft_model_dir / "consolidated.safetensors").exists():
                    self.use_eagle = True
                    xlogger.info(
                        "Draft checkpoint is a Mistral-native EAGLE model; "
                        "using the EAGLE drafter."
                    )
                if self.use_dflash and DFlashDrafter is None:
                    xlogger.warning(
                        "DFlash drafting requires the ReadyArt exllamav2 fork "
                        "(exllamav2.dflash_drafter). Disabling drafting."
                    )
                    self.use_mtp = False
                    self.use_dflash = False
                elif self.use_eagle and (EagleMistralDrafter is None or BuiltinMTPMPAdapter is None):
                    xlogger.warning(
                        "EAGLE drafting requires the ReadyArt exllamav2 fork "
                        "(exllamav2.eagle_drafter). Disabling drafting."
                    )
                    self.use_mtp = False
                    self.use_eagle = False
                else:
                    # DFlash default window is the checkpoint's block_size - 1
                    # (resolved at load); 16 here is provisional headroom for
                    # max_output_len until the drafter reports its window.
                    # EAGLE defaults to the proven W=3 sweet spot.
                    self._draft_window_cfg = draft_args.get("draft_num_tokens")
                    # Stashed here (create() scope): draft_args is NOT visible in
                    # load_model_sync(), where the drafter is constructed.
                    self._sparse_head_cfg = unwrap(draft_args.get("sparse_draft_head"), 0)
                    self.mtp_window = unwrap(
                        draft_args.get("draft_num_tokens"),
                        16 if self.use_dflash else (3 if self.use_eagle else 6),
                    )
                    self.draft_device = unwrap(draft_args.get("draft_device"), 0)
                    # Sparse-head subset precision override (also for DFlash);
                    # only set when present so a launch-time EXL2_SPARSE_WEIGHTS
                    # survives (unset = follow the drafter's weight mode).
                    _sw = draft_args.get("sparse_weights")
                    if _sw is not None:
                        os.environ["EXL2_SPARSE_WEIGHTS"] = str(_sw).strip().lower()
                    # Weight-only + own-KV precision apply to DFlash too (its drafter
                    # reads EXL2_MTP_WEIGHTS / EXL2_EAGLE_KV). Previously gated to
                    # non-DFlash, so DFlash silently stayed fp16 weights + fp16 draft
                    # KV regardless of mtp_weights/mtp_kv_cache -> master GPU OOM at B>1.
                    _mtp_wmode = _resolve_weight_mode(
                        draft_args.get("mtp_weights"),
                        unwrap(draft_args.get("mtp_int8_weights"), False),
                    )
                    os.environ["EXL2_MTP_WEIGHTS"] = _mtp_wmode
                    os.environ["EXL2_MTP_INT8_W"] = "1" if _mtp_wmode == "int8" else "0"
                    # int4 GEMV v2 (16-weight stripes, m<=4): on by default
                    # for int4; explicit mtp_int4_v2 overrides, launch-time
                    # flag survives when unset.
                    if draft_args.get("mtp_int4_v2") is not None:
                        os.environ["EXL2_MTP_INT4_V2"] = (
                            "1" if unwrap(draft_args.get("mtp_int4_v2"), True) else "0"
                        )
                    elif _mtp_wmode == "int4":
                        os.environ["EXL2_MTP_INT4_V2"] = "1"
                    # Drafter OWN-KV precision, per side (fp16/int8/q6/int4).
                    # Only set when present so a launch-time flag survives.
                    for _ck, _env in (("mtp_kv_cache", "EXL2_EAGLE_KV"),
                                      ("mtp_kv_cache_k", "EXL2_EAGLE_KV_K"),
                                      ("mtp_kv_cache_v", "EXL2_EAGLE_KV_V")):
                        _v = draft_args.get(_ck)
                        if _v is not None:
                            os.environ[_env] = str(_v).strip().lower()
                    if not self.use_dflash:
                        os.environ["EXL2_MTP_DRAFT_GRAPH"] = (
                            "1" if unwrap(draft_args.get("mtp_draft_graph"), True) else "0"
                        )
                        os.environ["EXL2_MTP_INT8_KV"] = (
                            "1" if unwrap(draft_args.get("mtp_int8_kv"), False) else "0"
                        )
                        os.environ["EXL2_MTP_TP"] = (
                            "1" if unwrap(draft_args.get("mtp_tp"), False) else "0"
                        )
                        # Config wins when explicitly set; otherwise keep the
                        # launch env (EXL2_EAGLE_VERIFY=1) instead of clobbering it.
                        _ev = unwrap(draft_args.get("eagle_verify"), None)
                        if _ev is None:
                            os.environ.setdefault("EXL2_EAGLE_VERIFY", "0")
                        else:
                            os.environ["EXL2_EAGLE_VERIFY"] = "1" if _ev else "0"
                    xlogger.info(
                        f"{'DFlash' if self.use_dflash else ('EAGLE' if self.use_eagle else 'MTP')} "
                        f"drafting enabled: "
                        f"{self.draft_model_dir} "
                        f"(window {self.mtp_window}, device cuda:{self.draft_device})"
                    )

        if draft_mode == "ngram":
            xlogger.warning(
                "Config-level ngram drafting is not supported by exllamav2. "
                "Use the speculative_ngram sampler option instead."
            )

        self.use_draft_model = bool(draft_args) and bool(draft_model_name) and draft_mode == "model"

        # Always disable draft if params are incorrectly configured
        if draft_mode == "model" and draft_args and draft_model_name is None:
            xlogger.warning(
                "Draft model is disabled because a model name "
                "wasn't provided. Please check your config.yml!"
            )
            self.use_draft_model = False

        if self.use_draft_model:
            self.draft_config = ExLlamaV2Config()
            draft_model_path = pathlib.Path(unwrap(draft_args.get("draft_model_dir"), "models"))
            draft_model_path = draft_model_path / draft_model_name

            self.draft_gpu_split = unwrap(draft_args.get("draft_gpu_split"), [])
            self.draft_model_dir = draft_model_path
            self.draft_config.model_dir = str(draft_model_path.resolve())
            self.draft_config.prepare()

        # MARK: User configuration

        # Get cache mode
        self.cache_mode = unwrap(kwargs.get("cache_mode"), "FP16")

        # INT8 KV shadow for plain decode (ReadyArt fork; default fp16). The env var
        # is read by the fork's cache constructor, so set it before load.
        os.environ["EXL2_KV_INT8"] = (
            "1" if unwrap(kwargs.get("kv_cache_int8"), False) else "0"
        )

        # Per-side / per-layer-class KV precision (ReadyArt fork). K and V are
        # independent, and the sliding-window layers have their own setting.
        # Only set the env when the config key is PRESENT: an absent key must not
        # clobber a launch-time EXL2_KV* flag (the config-default-over-env trap).
        # Explicit kv_cache* wins over the legacy kv_cache_int8 bool in the fork.
        for _cfg_key, _env in (
            ("kv_cache", "EXL2_KV"),
            ("kv_cache_k", "EXL2_KV_K"),
            ("kv_cache_v", "EXL2_KV_V"),
            ("swa_kv_cache", "EXL2_KV_SWA"),
            ("swa_kv_cache_k", "EXL2_KV_SWA_K"),
            ("swa_kv_cache_v", "EXL2_KV_SWA_V"),
        ):
            _v = kwargs.get(_cfg_key)
            if _v is not None:
                os.environ[_env] = str(_v).strip().lower()

        # Unified paged KV pool (ReadyArt fork; default OFF). Read by the fork's
        # tp_rank_cache / define_split at load. Only set when the config key is
        # PRESENT so an absent key never clobbers a launch-time EXL2_KV_POOL flag
        # (the config-default-over-env trap).
        _ukv = kwargs.get("unified_kv_cache")
        if _ukv is not None:
            os.environ["EXL2_KV_POOL"] = "1" if unwrap(_ukv, False) else "0"

        # INT8/INT4 weight-only lm_head (ReadyArt fork; default fp16). Read by the
        # fork's linear load path (HB16 heads only), so set it before load.
        _head_wmode = _resolve_weight_mode(
            kwargs.get("head_weights"), unwrap(kwargs.get("head_int8"), False)
        )
        os.environ["EXL2_HEAD_WEIGHTS"] = _head_wmode
        os.environ["EXL2_HEAD_INT8"] = "1" if _head_wmode == "int8" else "0"

        # Per-layer on-demand requant (ReadyArt fork; default off). Read by the
        # fork's load path (exllamav2/requant.py), so set it before load. The map
        # crosses as JSON; the never-upcast guard is enforced in the fork.
        os.environ["EXL2_REQUANT_WEIGHTS"] = str(
            unwrap(kwargs.get("requant_weights"), "off") or "off").strip().lower()
        _rq_map = unwrap(kwargs.get("requant_map"), None)
        if _rq_map:
            os.environ["EXL2_REQUANT_MAP"] = json.dumps(_rq_map)
        elif "EXL2_REQUANT_MAP" in os.environ:
            del os.environ["EXL2_REQUANT_MAP"]

        # MoE expert CPU/RAM offload by count (ReadyArt fork; default 0 = off). Read
        # by the MoE constructors (moe_mlp / gemma4_moe / nemochonk), so set it before
        # load. Accepts an expert count or 'all' / 'none'.
        _moe_off = unwrap(kwargs.get("moe_offload_experts"), 0)
        if isinstance(_moe_off, str):
            os.environ["EXL2_MOE_OFFLOAD"] = _moe_off.strip().lower() or "0"
        else:
            os.environ["EXL2_MOE_OFFLOAD"] = str(max(0, int(_moe_off or 0)))

        # Engram (n-gram) table storage: disk / ram / hybrid (ReadyArt fork). Read by
        # the ngram module constructor, so set it before load.
        os.environ["EXL2_NGRAM_MODE"] = str(unwrap(kwargs.get("ngram_mode"), "disk"))
        os.environ["EXL2_NGRAM_HYBRID_MB"] = str(unwrap(kwargs.get("ngram_hybrid_mb"), 1024))

        # Priority prompt scheduler (MP+MTP multi-batch): shortest-first admission
        # with a small micro-batch window for short prompts.
        self.priority_queue = unwrap(kwargs.get("priority_queue"), False)
        self.batch_window_ms = unwrap(kwargs.get("batch_window_ms"), 50)
        self.batch_window_max_tokens = unwrap(kwargs.get("batch_window_max_tokens"), 4096)
        self.priority_max_wait_ms = unwrap(kwargs.get("priority_max_wait_ms"), 30000)
        self.reprocess_min_tokens = unwrap(kwargs.get("reprocess_min_tokens"), 8192)
        self.reprocess_strikes = unwrap(kwargs.get("reprocess_strikes"), 2)
        self.reprocess_window_s = unwrap(kwargs.get("reprocess_window_s"), 300)
        self.reprocess_hold_ms = unwrap(kwargs.get("reprocess_hold_ms"), 5000)
        self.reprocess_max_wait_ms = unwrap(kwargs.get("reprocess_max_wait_ms"), 120000)
        self.max_reprocess_tokens = unwrap(kwargs.get("max_reprocess_tokens"), 0)
        self.priority_preempt = unwrap(
            kwargs.get("prompt_preempt"),
            unwrap(kwargs.get("priority_preempt"), False),
        )

        # Catch exllamav3 cache_mode
        if self.cache_mode != "FP16" and not self.cache_mode.startswith("Q"):
            xlogger.warning(
                f"Provided cache mode '{self.cache_mode}' is not a "
                "valid choice for exllamav2, please check your settings. "
                "Defaulting to FP16."
            )
            self.cache_mode = "FP16"

        # The SWA ring cache is FP16-only
        if self.is_swa and self.cache_mode != "FP16":
            xlogger.warning(
                "Quantized K/V cache modes are not supported with sliding-window "
                "attention. Defaulting to FP16."
            )
            self.cache_mode = "FP16"

        # Turn off GPU split if the user is using 1 GPU
        gpu_count = torch.cuda.device_count()
        gpu_split_auto = unwrap(kwargs.get("gpu_split_auto"), True)
        use_tp = unwrap(kwargs.get("tensor_parallel"), False)
        gpu_split = unwrap(kwargs.get("gpu_split"), [])
        gpu_device_list = list(range(0, gpu_count))

        # Set GPU split options
        if gpu_count == 1:
            self.gpu_split_auto = False
            xlogger.info("Disabling GPU split because one GPU is in use.")
        else:
            # Set tensor parallel
            if use_tp:
                self.use_tp = True

                # TP has its own autosplit loader
                self.gpu_split_auto = False

            # Enable manual GPU split if provided
            if gpu_split:
                self.gpu_split_auto = False
                self.gpu_split = gpu_split

                gpu_device_list = [
                    device_idx for device_idx, memory in enumerate(self.gpu_split) if memory > 0
                ]
            elif gpu_split_auto and not self.use_tp:
                # Otherwise fallback to autosplit settings
                self.gpu_split_auto = gpu_split_auto

                autosplit_reserve_megabytes = unwrap(kwargs.get("autosplit_reserve"), [96])

                # Reserve VRAM for each GPU
                self.autosplit_reserve = [
                    int(math.ceil(value * 1024**2)) for value in autosplit_reserve_megabytes
                ]

            # Change the GPU device list only if gpu_split's list is too small
            # This allows for an uneven list specification
            if self.draft_gpu_split and len(self.draft_gpu_split) > len(self.gpu_split):
                gpu_device_list = [
                    device_idx
                    for device_idx, memory in enumerate(self.draft_gpu_split)
                    if memory > 0
                ]

        # Tensor-parallel backend (ReadyArt fork: sp = single-process streaming TP,
        # mp = one worker process per GPU; nccl is an alias for mp)
        self.tp_backend = unwrap(kwargs.get("tensor_parallel_backend"), "native")
        if self.tp_backend == "nccl":
            self.tp_backend = "mp"
        if self.tp_backend in ("sp", "mp"):
            if self.tp_backend == "mp" and TPProcessGroup is None:
                xlogger.warning(
                    "The 'mp' tensor-parallel backend requires the ReadyArt exllamav2 "
                    "fork (exllamav2.tp_mp). Falling back to native TP."
                )
                self.tp_backend = "native"
            else:
                self.use_tp = True
                self.gpu_split_auto = False
                xlogger.info(f"Using fork tensor-parallel backend: {self.tp_backend}")
        elif self.tp_backend != "native":
            xlogger.warning(
                f"Unknown tensor_parallel_backend '{self.tp_backend}' for exllamav2. "
                "Options: native, sp, mp. Defaulting to native."
            )
            self.tp_backend = "native"

        # The paged TP attention kernel has no sliding-window support; SWA models
        # must use the fork's streaming (sp) or multiprocess (mp) path
        if self.is_swa and self.use_tp and self.tp_backend == "native":
            if ExLlamaV2Cache_SWA is not None:
                xlogger.warning(
                    "Sliding-window model with tensor parallelism: switching to the "
                    "fork 'sp' backend (the paged TP kernel does not support SWA)."
                )
                self.tp_backend = "sp"
            else:
                xlogger.warning(
                    "Sliding-window model with tensor parallelism requires the "
                    "ReadyArt exllamav2 fork. Falling back to autosplit."
                )
                self.use_tp = False
                self.gpu_split_auto = True

        # MTP drafting rides on the streaming generator, not the dynamic one.
        # DFlash/EAGLE require the MP backend (hidden states cross the worker pipes).
        if self.use_mtp and self.use_tp and self.tp_backend == "native":
            if self.use_dflash or self.use_eagle:
                xlogger.info(
                    f"{'DFlash' if self.use_dflash else 'EAGLE'} drafting with TP: "
                    "switching to the fork 'mp' backend."
                )
                self.tp_backend = "mp"
            else:
                xlogger.info("MTP drafting with TP: switching to the fork 'sp' backend.")
                self.tp_backend = "sp"
        if self.use_dflash and self.tp_backend != "mp":
            xlogger.warning(
                "DFlash drafting requires the fork 'mp' tensor-parallel backend "
                "(tensor_parallel_backend: mp). Disabling DFlash."
            )
            self.use_mtp = False
            self.use_dflash = False
        if self.use_eagle and self.use_tp and self.tp_backend != "mp":
            xlogger.warning(
                "EAGLE drafting with tensor parallelism requires the fork 'mp' "
                "backend (tensor_parallel_backend: mp). Disabling EAGLE."
            )
            self.use_mtp = False
            self.use_eagle = False

        self.fork_mode = self.use_mtp or self.tp_backend in ("sp", "mp")

        # SWA models on the non-TP path also use the streaming wrapper: the paged
        # dynamic generator's SWA ring protocol (prefill window_beg/ring shifts,
        # page reuse over rings) is not verified here, while the streaming path's
        # ring handling is. One job at a time, fresh prefill per job.
        if self.is_swa and not self.use_tp and ExLlamaV2Cache_SWA is not None:
            if not self.fork_mode:
                xlogger.info(
                    "Sliding-window model: using the streaming generation path "
                    "(batch size 1) for verified SWA ring handling."
                )
            self.fork_mode = True

        # Hybrid linear-attention models use the streaming wrapper: the paged dynamic
        # generator has no GDN-state protocol, while the streaming path's per-job fresh
        # prefill + single-token rewind backup is verified for the delta net. P6.
        if self.is_hybrid and not self.use_tp:
            if not self.fork_mode:
                xlogger.info(
                    "Hybrid linear-attention model: using the streaming generation path "
                    "(batch size 1)."
                )
            self.fork_mode = True

        if self.fork_mode and self.use_vision:
            xlogger.warning(
                "Vision input is not supported by the fork TP/MTP paths. Disabling vision."
            )
            self.use_vision = False

        # Hardcode max output length to 16 (MTP verify windows may need more)
        self.config.max_output_len = max(16, self.mtp_window + 1 if self.use_mtp else 16)

        # Set max batch size to the config override
        self.max_batch_size = unwrap(kwargs.get("max_batch_size"))
        if self.fork_mode:
            # MP multi-batch works with a real drafter (MTP) OR with no drafter
            # (draft_mode: disabled) via the weightless NullMTPDrafter (decode-only
            # W=0 rounds + per-slot prompt cache, no draft VRAM).
            if self.tp_backend == "mp" and (self.use_mtp or self.draft_mode == "disabled"):
                # MP + MTP supports slot-based multi-batch: one cache row per concurrent
                # job, batched graphed verify rounds, per-slot prompt cache. VRAM scales
                # linearly (KV cache + MTP shadow per row), so the default stays 1 and
                # the user opts in via max_batch_size.
                self.max_batch_size = max(1, int(self.max_batch_size or 1))
                if self.max_batch_size > 1:
                    xlogger.info(
                        f"Fork MP+MTP mode: multi-batch enabled (max_batch_size="
                        f"{self.max_batch_size}). KV cache and MTP shadow VRAM scale "
                        f"per concurrent slot."
                    )
            else:
                # SP / non-MTP fork paths own a single cache: one job at a time
                if self.max_batch_size is None or self.max_batch_size > 1:
                    xlogger.info("Fork TP/MTP mode: limiting max_batch_size to 1.")
                self.max_batch_size = 1

        # Built-in MTP: Qwen3.5/Qwen3.8 (GDN) on MP now supports per-row draft KV +
        # per-row GDN staging/rewind, so keep the user's max_batch_size. Flash-Next
        # (hyper-connections/PLE) and non-MP paths stay single-sequence.
        if self.use_builtin_mtp and self.max_batch_size != 1:
            _hc = getattr(self.config.arch.lm, "hc_residual", False)
            if _hc or getattr(self, "tp_backend", None) != "mp":
                xlogger.info("Built-in MTP: limiting max_batch_size to 1.")
                self.max_batch_size = 1

        # Prompt-cache RAM offload (opt-in, EXPERIMENTAL): idle lineages tier to
        # host RAM under a byte cap instead of being discarded when a cache row
        # is reused. MP + MTP only (the shadow/snapshot mechanics ride the MTP
        # gather protocol); DFlash keeps its own draft KV and is not supported.
        # Built-in Qwen3.5/Qwen3.8 MTP IS supported (the bundle carries the
        # drafter's own KV row + the hybrid GDN state); Qwen4-Exp (hc_residual)
        # has no append-capable drafter prefill, so it stays excluded.
        self.prompt_cache_offload = unwrap(kwargs.get("prompt_cache_offload"), False)
        self.prompt_cache_ram_limit_mb = unwrap(kwargs.get("prompt_cache_ram_limit_mb"), 8192)
        self.prompt_cache_disk_path = unwrap(kwargs.get("prompt_cache_disk_path"), "") or ""
        self.prompt_cache_disk_limit_mb = unwrap(kwargs.get("prompt_cache_disk_limit_mb"), 102400)
        # Persistent disk tier (default ON): lineages survive restarts, flushed
        # at shutdown; invalidated only by model/setting change. None = unset
        # (keep any launch-time EXL2_PROMPT_DISK_PERSIST); explicit wins.
        self.prompt_cache_disk_persist = kwargs.get("prompt_cache_disk_persist")
        if self.prompt_cache_disk_persist is not None:
            os.environ["EXL2_PROMPT_DISK_PERSIST"] = (
                "1" if self.prompt_cache_disk_persist else "0")
        else:
            os.environ.setdefault("EXL2_PROMPT_DISK_PERSIST", "1")
        # V2 split store (opt-in second system): lookup metadata on SSD/NVMe,
        # K/V payloads on a separate high-bandwidth low-IOPS volume (RAID0 HDD),
        # NO RAM tier. Enabling it disables the first system (RAM offload +
        # single-path disk tier). Same mp+MTP gate as the first system.
        self.prompt_cache_v2_metadata_path = unwrap(
            kwargs.get("prompt_cache_v2_metadata_path"), "") or ""
        self.prompt_cache_v2_data_path = unwrap(
            kwargs.get("prompt_cache_v2_data_path"), "") or ""
        self.prompt_cache_v2_limit_mb = unwrap(
            kwargs.get("prompt_cache_v2_limit_mb"), 512000)
        _v2_meta = os.environ.get(
            "EXL2_PROMPT_V2_META_PATH", self.prompt_cache_v2_metadata_path)
        _v2_data = os.environ.get(
            "EXL2_PROMPT_V2_DATA_PATH", self.prompt_cache_v2_data_path)
        _v2_on = (bool(_v2_meta) and bool(_v2_data)
                  and self.prompt_cache_v2_limit_mb > 0
                  and os.environ.get("EXL2_PROMPT_V2", "1") != "0")
        if self.prompt_cache_offload or self.prompt_cache_disk_path or _v2_on:
            _hc_off = getattr(self.config.arch.lm, "hc_residual", False)
            # Cold tiers ride the MP slot scheduler: either a real MTP drafter, or
            # no drafter (draft_mode: disabled) with multi-batch via the weightless
            # NullMTPDrafter (decode-only W=0; target KV still cached per slot).
            _mtp_ok = self.use_mtp and (not self.use_builtin_mtp or not _hc_off)
            # No-drafter (draft_mode: disabled) rides the weightless NullMTPDrafter
            # at W=0. Works at ANY batch size: batch>1 uses the slot scheduler,
            # batch==1 uses the sequential MP+MTP path (MTPMPDriver graphs +
            # per-row paged-pool V2 offload). The cold tier is not batch-gated.
            _null_ok = self.draft_mode == "disabled"
            if not (self.tp_backend == "mp" and (_mtp_ok or _null_ok)):
                xlogger.warning(
                    "prompt_cache_offload / prompt_cache_disk_path / "
                    "prompt_cache_v2_* require the mp "
                    "tensor-parallel backend with MTP drafting (or draft_mode: "
                    "disabled for the no-drafter path, any batch size; "
                    "Qwen4-Exp built-in MTP is not supported). Disabling the cold tiers."
                )
                self.prompt_cache_offload = False
                self.prompt_cache_disk_path = ""
                self.prompt_cache_v2_metadata_path = ""
                self.prompt_cache_v2_data_path = ""
                _v2_on = False
            elif _v2_on:
                if self.prompt_cache_offload or self.prompt_cache_disk_path:
                    xlogger.info(
                        "prompt_cache_v2 split store enabled: disabling the "
                        "first prompt-cache system (RAM offload + disk tier)."
                    )
                self.prompt_cache_offload = False
                self.prompt_cache_disk_path = ""
                xlogger.info(
                    f"Fork MP+MTP: prompt-cache V2 split store enabled "
                    f"(metadata SSD {_v2_meta}, data {_v2_data}, cap "
                    f"{self.prompt_cache_v2_limit_mb} MB; NO RAM tier; "
                    f"oldest/least-used lineages evicted first; PERSISTS across "
                    f"restarts/reboots, flushed at shutdown, invalidated on "
                    f"model/setting change)."
                )
            else:
                _tiers = []
                if self.prompt_cache_offload:
                    _tiers.append(f"RAM cap {self.prompt_cache_ram_limit_mb} MB")
                if self.prompt_cache_disk_path:
                    _tiers.append(
                        f"DISK cap {self.prompt_cache_disk_limit_mb} MB at "
                        f"{self.prompt_cache_disk_path}")
                xlogger.info(
                    f"Fork MP+MTP: prompt-cache cold tier enabled "
                    f"({', '.join(_tiers)}; oldest/least-used lineages evicted first; "
                    f"disk cache "
                    f"{'PERSISTS across restarts, flushed at shutdown, invalidated on model/setting change' if os.environ.get('EXL2_PROMPT_DISK_PERSIST', '1') != '0' else 'resets on restart/model change'})."
                )
        # Restored continuations attend DEQUANTIZED history (fp16 staging rebuilt
        # from the quantized primary). Sub-int8 V precision (q6/int4) adds enough
        # reconstruction error over long restored history to drift model behavior
        # (observed 2026-12-06: thought channel stops opening on followups at ~8k+
        # while a fresh exact-fp16 prefill of the same prompt thinks). Warn so the
        # precision/VRAM tradeoff is explicit instead of a silent behavior regression.
        if (self.prompt_cache_offload or self.prompt_cache_disk_path or _v2_on) and \
                str(getattr(self, "kv_cache_v", "")).lower() in ("q6", "6", "int4", "4"):
            xlogger.warning(
                f"kv_cache_v={getattr(self, 'kv_cache_v', '?')} is lossy for restored "
                f"prompt-cache continuations (dequantized history error accumulates "
                f"over replies; can suppress the thought channel at long context). "
                f"Prefer kv_cache_v: int8 or fp16 when continuations/cold tiers are used."
            )

        # Startup warmup (ReadyArt fork): run short dummy MTP generations (chat +
        # completion) through the serving path after load so CUDA graphs capture and
        # kernels JIT before the first real request. Off by default; see _warmup().
        self.warmup = unwrap(kwargs.get("warmup"), False)
        self.warmup_tokens = unwrap(kwargs.get("warmup_tokens"), 32)

        # Check whether the user's configuration supports flash/paged attention
        # Also check if exl2 has disabled flash attention
        if exllama_disabled_flash_attn(
            self.config.no_flash_attn
        ) or not hardware_supports_flash_attn(gpu_device_list):
            gpu_unsupported_message = (
                "An unsupported GPU is found in this configuration. "
                "Switching to compatibility mode. \n"
                "This disables parallel batching "
                "and features that rely on it (ex. CFG). \n"
                "To disable compatability mode, all GPUs must be ampere "
                "(30 series) or newer. AMD GPUs are not supported."
            )

            xlogger.warning(gpu_unsupported_message)

            self.config.no_flash_attn = True
            if self.draft_config:
                self.draft_config.no_flash_attn = True
            self.paged = False
            self.max_batch_size = 1
            torch.backends.cuda.enable_flash_sdp(False)

        # Grab user-set max seq len
        user_max_seq_len = kwargs.get("max_seq_len")

        # Set k/v cache size
        # cache_size is only relevant when paged mode is enabled
        if self.paged:
            user_cache_size = coalesce(kwargs.get("cache_size"), user_max_seq_len, 4096)
            # Apply the configured max_seq_len BEFORE adjust_cache_size reads it.
            # config.prepare() overwrites max_seq_len with the checkpoint's
            # max_position_embeddings, so adjusting the cache first compared the
            # MODEL's limit (e.g. 1048576) against cache_size -- warning about a
            # max_seq_len the user never set, and mis-firing the CFG heuristic.
            # Unset stays at the model limit; adjust_max_seq_len resolves it below.
            if user_max_seq_len:
                self.config.max_seq_len = user_max_seq_len
            self.cache_size = self.adjust_cache_size(user_cache_size)
            self.config.max_seq_len = self.adjust_max_seq_len(user_max_seq_len)
        else:
            self.config.max_seq_len = unwrap(
                user_max_seq_len,
                min(hf_model.hf_config.get_max_position_embeddings(), 4096),
            )
            self.cache_size = self.config.max_seq_len

        # Set the rope scale
        self.config.scale_pos_emb = unwrap(kwargs.get("rope_scale"), self.config.scale_pos_emb)

        # Sets rope alpha value.
        # Utilize the model's max_position_embeddings as a base value
        # Automatically calculate if unset or defined as an "auto" literal.
        rope_alpha = unwrap(kwargs.get("rope_alpha"), "auto")
        if rope_alpha == "auto":
            self.config.scale_alpha_value = calculate_rope_alpha(
                hf_model.hf_config.get_max_position_embeddings(), self.config.max_seq_len
            )
        else:
            self.config.scale_alpha_value = rope_alpha

        # Try to set prompt template
        self.prompt_template = await find_prompt_template(
            kwargs.get("prompt_template"), model_directory
        )

        # Tool calling
        self.tool_format = kwargs.get("tool_format")
        if self.tool_format and not is_supported_format(self.tool_format):
            xlogger.warning(f"Unrecognized tool_format in config: {self.tool_format}")
            self.tool_format = None
        if self.tool_format:
            xlogger.info(f"Using tool format: {self.tool_format}")

        # Catch all for template lookup errors
        if self.prompt_template:
            xlogger.info(
                f'Using template "{self.prompt_template.name}" for chat completions.',
                {"raw": self.prompt_template.raw_template},
            )
        else:
            xlogger.warning(
                "Chat completions are disabled because a prompt "
                "template wasn't provided or auto-detected."
            )

        # Make sure chunk size is >= 256, keep near or below max seq len
        user_chunk_size = unwrap(kwargs.get("chunk_size"), 2048)
        chunk_size = sorted((256, user_chunk_size, self.config.max_seq_len))[1]
        chunk_remainder = chunk_size % 256
        if chunk_remainder != 0:
            rounded_chunk_size = int(256 * ((chunk_size - chunk_remainder) / 256 + 1))

            xlogger.warning(
                f"The given chunk size ({chunk_size}) is "
                "not a multiple of 256.\n"
                "Overriding chunk_size with an overestimated value of "
                f"{rounded_chunk_size} tokens."
            )
            chunk_size = rounded_chunk_size
        self.config.max_input_len = chunk_size
        self.config.max_attention_size = chunk_size**2
        # SWA ring depth is bounded by this tile, NOT chunk_size: the ring is allocated
        # per sliding layer per batch slot (+ idle lineages), so coupling it to chunk_size
        # made 2048->4096 cost ~2 GiB/rank on Gemma-4. model.forward caps the chunk at
        # ring - window + 1, so prefill tiles at the tile size instead of truncating.
        self.config.swa_prefill_tile = unwrap(kwargs.get("swa_prefill_tile"), 2048)

        # Set user-configured draft model values
        if self.use_draft_model:
            self.draft_config.max_seq_len = self.config.max_seq_len

            self.draft_config.scale_pos_emb = unwrap(draft_args.get("draft_rope_scale"), 1.0)

            # Set draft rope alpha. Follows same behavior as model rope alpha.
            # Use the max_position_embeddings of the model
            draft_rope_alpha = unwrap(draft_args.get("draft_rope_alpha"), "auto")
            if draft_rope_alpha == "auto":
                self.draft_config.scale_alpha_value = calculate_rope_alpha(
                    hf_model.hf_config.get_max_position_embeddings(),
                    self.draft_config.max_seq_len,
                )
            else:
                self.draft_config.scale_alpha_value = draft_rope_alpha

            # Set draft cache mode
            self.draft_cache_mode = unwrap(draft_args.get("draft_cache_mode"), "FP16")

            # Catch exllamav3 draft_cache_mode
            if self.draft_cache_mode != "FP16" and not self.draft_cache_mode.startswith("Q"):
                xlogger.warning(
                    f"Provided draft cache mode '{self.draft_cache_mode}' is not a "
                    "valid choice for exllamav2, please check your settings. "
                    "Defaulting to FP16."
                )
                self.draft_cache_mode = "FP16"

            # Edit the draft config size
            if chunk_size:
                self.draft_config.max_input_len = chunk_size
                self.draft_config.max_attention_size = chunk_size**2

        # Reasoning mode
        self.reasoning = kwargs.get("reasoning", False)
        self.reasoning_start_token = kwargs.get("reasoning_start_token", "<think>")
        self.reasoning_end_token = kwargs.get("reasoning_end_token", "</think>")
        self.reasoning_suppress_header = kwargs.get("reasoning_suppress_header", None)
        self.force_enable_thinking = kwargs.get("force_enable_thinking", False)
        self.force_thought_block = kwargs.get("force_thought_block", False)
        # Reasoning budget: cap thought-channel tokens, then force the closer +
        # a nudge message and let the model answer. 0 = off (default).
        self.reasoning_budget_tokens = unwrap(kwargs.get("reasoning_budget_tokens"), 0)
        self.reasoning_budget_message = unwrap(kwargs.get("reasoning_budget_message"), "")
        # Trailing assistant-turn closer(s) the chat template appends to a final
        # assistant message. continue_final_message strips the matching suffix so
        # the prompt ends at the partial content (true continuation). Per family.
        self.continuation_closers: list = []

        # Gemma-4 conveniences: its reasoning channel is <|channel>thought\n ...
        # <channel|> (enabled via <|think|> in the system turn, which the model's
        # chat template injects for enable_thinking), and its native tool-call
        # syntax is handled by the 'gemma4' tool format.
        _hf_cfg = hf_model.hf_config
        self.is_gemma4 = (_hf_cfg.model_type or "").startswith("gemma4") or any(
            "gemma4" in arch.lower() for arch in (_hf_cfg.architectures or [])
        )
        if self.is_gemma4:
            if (
                self.reasoning
                and self.reasoning_start_token == "<think>"
                and self.reasoning_end_token == "</think>"
            ):
                # The thought channel opens with <|channel>thought\n, but that
                # spans multiple tokens; the stream collector matches tags per
                # chunk. Use the single-token opener and strip the "thought\n"
                # header from the reasoning block instead.
                self.reasoning_start_token = "<|channel>"
                self.reasoning_end_token = "<channel|>"
                if self.reasoning_suppress_header is None:
                    self.reasoning_suppress_header = "thought\n"
                xlogger.info(
                    "Gemma-4 detected: using thought-channel reasoning tags "
                    "(<|channel> / <channel|>, suppress header 'thought\\n')."
                )
            if not self.tool_format:
                self.tool_format = "gemma4"
                xlogger.info("Gemma-4 detected: defaulting tool_format to 'gemma4'.")
            # A final assistant turn is closed with '<turn|>\n'; strip it for
            # continue_final_message so generation appends to the partial content.
            self.continuation_closers = ["<turn|>\n", "<turn|>"]

        # Qwen3.5/3.8 conveniences: native tool calls use the pseudo-XML
        # tool_call / function= / parameter= syntax (the 'qwen3_5' format),
        # and the chat template only accepts reasoning_effort xhigh/medium/low
        # (it raises on anything else), so OAI "high" aliases to "xhigh".
        self.reasoning_effort_aliases = {}
        self.is_qwen3_5 = (_hf_cfg.model_type or "").startswith("qwen3_5") or any(
            "qwen3_5" in arch.lower() for arch in (_hf_cfg.architectures or [])
        )
        if self.is_qwen3_5:
            self.reasoning_effort_aliases = {"high": "xhigh"}
            if not self.tool_format:
                self.tool_format = "qwen3_5"
                xlogger.info("Qwen3.5/3.8 detected: defaulting tool_format to 'qwen3_5'.")

        # Mistral Medium 3.5 conveniences (e.g. Behemoth-128B-v3): dense Mistral
        # arch with YaRN rope. Its template emits [THINK]...[/THINK] reasoning
        # chunks, [TOOL_CALLS]name[ARGS]{...} calls (the 'mistral' format), and a
        # [MODEL_SETTINGS] block gated on reasoning_effort in {none, high} -- it
        # RAISES on any other value, so OAI levels alias onto the two tiers
        # (none/minimal/low -> none, medium/high/xhigh -> high).
        _rope_params = getattr(_hf_cfg, "rope_parameters", None) or \
            getattr(_hf_cfg, "rope_scaling", None) or {}
        _is_yarn = isinstance(_rope_params, dict) and \
            (_rope_params.get("rope_type") or _rope_params.get("type")) == "yarn"
        self.is_mistral3_5 = (_hf_cfg.model_type or "") == "mistral" and _is_yarn
        if self.is_mistral3_5:
            self.reasoning_effort_aliases = {
                "minimal": "none",
                "low": "none",
                "medium": "high",
                "xhigh": "high",
            }
            if (
                self.reasoning
                and self.reasoning_start_token == " assistant"
                and self.reasoning_end_token == "\n"
            ):
                self.reasoning_start_token = "[THINK]"
                self.reasoning_end_token = "[/THINK]"
                xlogger.info(
                    "Mistral Medium 3.5 detected: using [THINK] / [/THINK] "
                    "reasoning tags."
                )
            if not self.tool_format:
                self.tool_format = "mistral"
                xlogger.info(
                    "Mistral Medium 3.5 detected: defaulting tool_format to 'mistral'."
                )

        # Muse-Glimmer conveniences (meta-models/Muse-Glimmer-1.5-30B): reasoning is a
        # "to=self" channel (<|start|>assistant to=self<|message|>...<|eom|>), the answer
        # is to=user/commentary, and tool calls are to=<tool> channels carrying an
        # <atem:function_calls> XML block (the 'muse' format). The generation prompt ends
        # at "<|start|>assistant"; the model continues " to=self<|message|>" (leading
        # space). reasoning_effort uses low/medium/high/xhigh (OAI "high" -> "xhigh").
        # NemoChonk (Mistral Large 5 "Nano") shares Muse's to=self / to=user recipient
        # channel protocol (thought = to=self ... <|eom|>, answer = to=user ... <|eot|>),
        # so it reuse the Muse channel parser + reasoning tags below. Its template's
        # reasoning_effort tiers differ (low/high/max, not xhigh) -- handled separately.
        self.is_nemochonk = any(
            "nemochonk" in arch.lower() for arch in (_hf_cfg.architectures or [])
        )
        # NemoChonk's template is the Mistral format ([THINK]...[/THINK] reasoning,
        # [TOOL_CALLS]name[ARGS]{...} tools, [INST] turns) -- NOT Muse's to=self/to=user
        # recipient channels. It must use the generic think-tag splitter (is_muse stays
        # False); folding it into the Muse channel parser meant [/THINK] was never
        # recognized and the reply stayed trapped in reasoning_content. Its
        # reasoning_effort tiers are low/high/max (the template raises on anything else).
        if self.is_nemochonk:
            self.reasoning_effort_aliases = {
                "xhigh": "max",
                "medium": "high",
                "none": "low",
                "minimal": "low",
            }
            if (
                self.reasoning
                and self.reasoning_start_token == "<think>"
                and self.reasoning_end_token == "</think>"
            ):
                self.reasoning_start_token = "[THINK]"
                self.reasoning_end_token = "[/THINK]"
                xlogger.info(
                    "NemoChonk detected: using [THINK] / [/THINK] reasoning tags."
                )
            if not self.tool_format:
                self.tool_format = "mistral"
                xlogger.info("NemoChonk detected: defaulting tool_format to 'mistral'.")
            # Mistral-class outlier-heavy K/V: a single hd-wide int8 scale (the
            # legacy default) quantizes DSA hd256 coarsely and dulls output.
            # Per-group(32) scales are finer (8/head), measured lower round-trip
            # error, and faster here. Default for NemoChonk; explicit env wins.
            os.environ.setdefault("EXL2_KV_INT8_GROUP", "32")

        self.is_muse = (_hf_cfg.model_type or "").startswith("muse_glimmer") or any(
            "museglimmer" in arch.lower() for arch in (_hf_cfg.architectures or [])
        )
        if self.is_muse:
            # The Muse template accepts ONLY low/medium/high/xhigh and raises on
            # anything else -- there is no "off" tier. OAI "high" -> "xhigh";
            # "none"/"minimal" (the /chat generators' JSON-only calls) -> "low",
            # the smallest supported reasoning strength (8). The channel parser
            # keeps that brief thought in reasoning_content, so content stays
            # clean JSON for the generators.
            self.reasoning_effort_aliases = {
                "high": "xhigh",
                "none": "low",
                "minimal": "low",
            }
            # Answer recipient continuation for lora.force_answer_channel. The Muse
            # generation prompt ends at "<|start|>assistant", so prefilling this puts
            # generation in the ANSWER channel instead of the thought channel.
            # UNCONDITIONAL: a protocol constant, not a reasoning setting. Inside the
            # reasoning-gated tag override below it was never set when the user ran
            # reasoning:false, which silently made force_answer_channel a no-op.
            self.answer_channel_token = " to=user<|message|>"
            if (
                self.reasoning
                and self.reasoning_start_token == "<think>"
                and self.reasoning_end_token == "</think>"
            ):
                # The constructor defaults are "<think>" / "</think>" (not ""),
                # so the override must match those -- same contract as the Gemma-4
                # block above. With the wrong tags the reasoning budget never arms
                # on Muse's real opener and the thought phase runs unbounded.
                self.reasoning_start_token = " to=self<|message|>"
                self.reasoning_end_token = "<|eom|>"
                xlogger.info(
                    "Muse-Glimmer detected: using to=self channel reasoning tags "
                    "(' to=self<|message|>' / '<|eom|>')."
                )
            if not self.tool_format:
                self.tool_format = "muse"
                xlogger.info("Muse-Glimmer detected: defaulting tool_format to 'muse'.")
            # A final assistant message closes with '<|eot|>' (recipient=user,
            # end_turn) or '<|eom|>' (self/commentary); strip it for
            # continue_final_message so generation appends to the partial content.
            self.continuation_closers = ["<|eot|>", "<|eom|>"]

        # Animus (L3.3-70B-Animus-*): a Llama-3.3-70B finetune with Qwen3-style CoT
        # ( / , tokens 128011/128012). THIS finetune only -- not the rest
        # of the Llama-3.3 family -- defaults to thinking ON and keeps the thinking
        # spans in history/output:
        #   chat_template_kwargs: {enable_thinking: true, preserve_thinking: true}
        #   skip_special_tokens: false  (decode_special_tokens=True)
        # The template already defaults both kwargs true; force_enable_thinking makes
        # enable_thinking explicit server-side, and the template-var default below
        # pins preserve_thinking. Request-level values still override these defaults.
        self.is_animus = "animus" in self.model_dir.name.lower()
        self.default_template_vars = {}
        self.default_decode_special_tokens = True
        if self.is_animus:
            self.force_enable_thinking = True
            self.default_template_vars = {"enable_thinking": True, "preserve_thinking": True}
            self.default_decode_special_tokens = True
            xlogger.info(
                "Animus detected: thinking ON by default "
                "(enable_thinking=true, preserve_thinking=true, skip_special_tokens=false)."
            )

        # Return the created instance
        return self

    def adjust_cache_size(self, cache_size):
        # Enforce a multiple of 256 for cache size
        # Overestimate to ensure that the cache isn't below max_seq_len
        cache_remainder = cache_size % 256
        if cache_remainder != 0:
            rounded_cache_size = int(256 * ((cache_size - cache_remainder) / 256 + 1))

            xlogger.warning(
                f"The given cache size ({cache_size}) is "
                "not a multiple of 256.\n"
                "Overriding cache_size with an overestimated value of "
                f"{rounded_cache_size} tokens."
            )

            cache_size = rounded_cache_size

        if self.config.max_seq_len > cache_size:
            # Clamp silently: adjust_max_seq_len() runs immediately after with the
            # final cache_size and owns the user-facing warning. Warning here too
            # would print the same message twice.
            self.config.max_seq_len = cache_size

        # Warn user if cache size may be inadequate for CFG
        if cache_size < 2 * self.config.max_seq_len:
            xlogger.warning(
                f"The given cache_size ({cache_size}) is less than 2 * max_seq_len "
                "and may be too small for requests using CFG. \n"
                "Ignore this warning if you do not plan on using CFG."
            )

        return cache_size

    def adjust_max_seq_len(self, max_seq_len):
        print(f"User max seq len {max_seq_len}")
        if not max_seq_len:
            default_max_seq_len = min(
                self.hf_model.hf_config.get_max_position_embeddings(), self.cache_size
            )

            xlogger.warning(
                f"max_seq_len is undefined. Overriding to {default_max_seq_len} tokens."
            )
            max_seq_len = default_max_seq_len
        elif max_seq_len > self.cache_size:
            xlogger.warning(
                f"The given max_seq_len ({max_seq_len}) is larger than the cache size "
                f"and will be limited to {self.cache_size} tokens."
            )
            max_seq_len = self.cache_size

        return max_seq_len

    def model_info(self):
        draft_model_card: ModelCard = None
        if self.draft_config:
            draft_model_params = ModelCardParameters(
                max_seq_len=self.draft_config.max_seq_len,
                rope_scale=self.draft_config.scale_pos_emb,
                rope_alpha=self.draft_config.scale_alpha_value,
                cache_mode=self.draft_cache_mode,
            )

            draft_model_card = ModelCard(
                id=self.draft_model_dir.name,
                parameters=draft_model_params,
            )
        elif self.use_mtp:
            draft_model_card = ModelCard(
                id=self.draft_model_dir.name,
                parameters=ModelCardParameters(
                    draft_mode="dflash" if self.use_dflash else ("eagle" if self.use_eagle else "mtp")),
            )

        model_params = ModelCardParameters(
            max_seq_len=self.config.max_seq_len,
            cache_size=self.cache_size,
            rope_scale=self.config.scale_pos_emb,
            rope_alpha=self.config.scale_alpha_value,
            max_batch_size=self.max_batch_size,
            cache_mode=self.cache_mode,
            chunk_size=self.config.max_input_len,
            use_vision=self.use_vision,
            draft=draft_model_card,
            tensor_parallel=self.use_tp,
            tensor_parallel_backend=self.tp_backend if self.use_tp else None,
            use_mtp=self.use_mtp,
            flashinfer=self.use_flashinfer,
        )

        if self.prompt_template:
            model_params.prompt_template = self.prompt_template.name
            model_params.prompt_template_content = self.prompt_template.raw_template

        from common.tabby_config import config as _tabby_config
        model_card = ModelCard(
            id=_tabby_config.model.model_alias or self.model_dir.name,
            parameters=model_params,
        )

        return model_card

    async def wait_for_jobs(self, skip_wait: bool = False):
        """Polling mechanism to wait for pending generation jobs."""

        if not self.generator:
            return

        # Immediately abort all jobs if asked
        if skip_wait:
            xlogger.warning(
                "Immediately terminating all jobs. Clients will have their requests cancelled.\n"
            )

            for job in self.active_job_ids.values():
                if job:
                    await job.cancel()

        while len(self.active_job_ids) > 0:
            await asyncio.sleep(0.01)

    async def load(self, progress_callback=None):
        """
        Load model

        Args:
            progress_callback (function, optional): A function to call for each
                module loaded.

                Prototype:
                def progress(loaded_modules: int, total_modules: int)
        """

        async for _ in self.load_gen(progress_callback):
            pass

    async def load_gen(self, progress_callback=None, **kwargs):
        """Loads a model and streams progress via a generator."""

        # Indicate that model load has started
        # Do this operation under the load lock's context
        try:
            await self.load_lock.acquire()

            # Wait for existing generation jobs to finish
            await self.wait_for_jobs(kwargs.get("skip_wait"))

            # Streaming gen for model load progress
            model_load_generator = self.load_model_sync(progress_callback)
            async for value in iterate_in_threadpool(model_load_generator):
                yield value

            # Create async generator
            await self.create_generator()

            # Clean up any extra vram usage from torch and cuda
            # (Helps reduce VRAM bottlenecking on Windows)
            gc.collect()
            torch.cuda.empty_cache()

            # Cleanup and update model load state
            self.loaded = True
            xlogger.info("Model successfully loaded.")

            # Config-gated startup warmup: capture graphs / JIT kernels through the
            # real serving path so the first real request is fast. Runs under the
            # load lock (requests wait until warm); failures never block the load.
            if self.warmup:
                await self._warmup()
        finally:
            self.load_lock.release()

            async with self.load_condition:
                self.load_condition.notify_all()

    async def _warmup(self):
        """Config-gated startup warmup (model.warmup). Runs short dummy generations
        through the REAL serving path -- a chat-formatted and a raw-completion
        request -- so the target/drafter CUDA graphs capture and kernels JIT before
        the first real request (which otherwise pays the one-time capture cost).
        Uses the MTP speculative path when drafting is enabled. Output is discarded;
        any failure is logged and never blocks the load. Each request is bounded by a
        timeout so a stalled warmup cannot wedge startup."""
        if self.generator is None:
            xlogger.warning("Warmup skipped: no generator.")
            return
        n = max(1, int(self.warmup_tokens))
        xlogger.info(
            f"Warmup enabled: generating {n} tokens per request (chat + completion)..."
        )

        prompts = []
        # Raw-completion prompt (repeated prose to give the prefill some length).
        completion_text = (
            "The history of computing began with simple mechanical calculators. "
            "Over the following decades machines grew from room-sized devices into "
            "the connected computers we use today, transforming how people work and "
            "communicate. "
        ) * 3
        try:
            prompts.append(("completion", self.encode_tokens(completion_text)))
        except Exception as e:
            xlogger.warning(f"Warmup: completion prompt encode failed: {e}")
        # Chat-formatted prompt rendered through the model's chat template.
        try:
            if self.prompt_template is not None:
                tv = {
                    "messages": [
                        {"role": "user",
                         "content": "Hello! Briefly explain what a neural network is."}
                    ],
                    "add_generation_prompt": True,
                    **self.get_special_tokens(),
                }
                chat_prompt = await self.prompt_template.render(tv)
                bos = self.tokenizer.bos_token
                if bos and self.hf_model.add_bos_token() and chat_prompt.startswith(bos):
                    chat_prompt = chat_prompt.removeprefix(bos)
                prompts.append(("chat", self.encode_tokens(chat_prompt)))
        except Exception as e:
            xlogger.warning(f"Warmup: chat prompt render failed: {e}")

        if not prompts:
            xlogger.warning("Warmup: no prompts could be built; skipping.")
            return

        settings = ExLlamaV2Sampler.Settings.greedy()
        job_cls = ExLlamaV2ForkJobAsync if self.fork_mode else ExLlamaV2DynamicJobAsync
        max_prompt = max(16, self.config.max_seq_len - n - 8)
        for label, ids in prompts:
            if len(ids) > max_prompt:
                ids = ids[:max_prompt]
            input_ids = torch.tensor([ids], dtype=torch.long)
            job = None
            t0 = time.perf_counter()
            try:
                job = job_cls(
                    self.generator,
                    input_ids=input_ids,
                    max_new_tokens=n,
                    gen_settings=settings,
                    identifier=f"warmup-{label}",
                )

                async def _drain(j):
                    async for _ in j:
                        pass

                await asyncio.wait_for(_drain(job), timeout=180)
                xlogger.info(
                    f"Warmup {label} done in {time.perf_counter() - t0:.2f}s "
                    f"({input_ids.shape[-1]} prompt tokens, {n} generated)."
                )
            except asyncio.TimeoutError:
                xlogger.warning(f"Warmup {label} timed out (>180s); cancelling.")
                if job is not None:
                    try:
                        await job.cancel()
                    except Exception:
                        pass
            except Exception as e:
                xlogger.warning(f"Warmup {label} failed: {e}")
                if job is not None:
                    try:
                        await job.cancel()
                    except Exception:
                        pass
        xlogger.info("Warmup complete.")

    @torch.inference_mode()
    def load_model_sync(self, progress_callback=None):
        """
        Synchronous generator for loading.

        Args:
            progress_callback (function, optional): A function to call for each
                module loaded.

                Prototype:
                def progress(loaded_modules: int, total_modules: int)

        Runs under a shared inference mode context.
        """

        # Reset tokenizer namespace vars and create a tokenizer
        ExLlamaV2Tokenizer.unspecial_piece_to_id = {}
        ExLlamaV2Tokenizer.unspecial_id_to_piece = {}
        ExLlamaV2Tokenizer.extended_id_to_piece = {}
        ExLlamaV2Tokenizer.extended_piece_to_id = {}

        self.tokenizer = ExLlamaV2Tokenizer(self.config)

        # Calculate autosplit reserve for all GPUs
        gpu_count = torch.cuda.device_count()
        autosplit_reserve = self.autosplit_reserve + [0] * (gpu_count - len(self.autosplit_reserve))

        # Load draft model if a config is present
        if self.draft_config:
            self.draft_model = ExLlamaV2(self.draft_config)
            xlogger.info("Loading draft model: " + self.draft_config.model_dir)

            # Draft uses the autosplit loader, so create a cache that reflects this
            draft_cache_class = self.get_cache_class(self.draft_cache_mode)

            if self.draft_gpu_split:
                xlogger.info("Loading with a manual GPU split (or a one GPU setup)")

                for value in self.draft_model.load_gen(
                    self.draft_gpu_split,
                    callback_gen=progress_callback,
                ):
                    if value:
                        yield value

                self.draft_cache = self.create_cache(
                    cache_class=draft_cache_class,
                    autosplit=False,
                    use_tp=False,
                    model=self.draft_model,
                )
            else:
                xlogger.info("Loading with autosplit")

                self.draft_cache = self.create_cache(
                    cache_class=draft_cache_class,
                    autosplit=True,
                    use_tp=False,
                    model=self.draft_model,
                )

                for value in self.draft_model.load_autosplit_gen(
                    self.draft_cache,
                    reserve_vram=autosplit_reserve,
                    last_id_only=True,
                    callback_gen=progress_callback,
                ):
                    if value:
                        yield value

            # Test VRAM allocation with a full-length forward pass
            input_ids = torch.zeros((1, self.config.max_input_len), dtype=torch.long)
            self.draft_model.forward(input_ids, cache=self.cache, preprocess_only=True)

        # Load vision tower if it exists
        if self.use_vision:
            self.vision_model = ExLlamaV2VisionTower(self.config)

            for value in self.vision_model.load_gen(callback_gen=progress_callback):
                if value:
                    yield value

        # Get class of the model cache (SWA models need the fork's ring cache)
        cache_class = self.get_cache_class(self.cache_mode)
        if self.is_swa and ExLlamaV2Cache_SWA is not None:
            cache_class = ExLlamaV2Cache_SWA
        # Hybrid linear-attention backbone needs the GDN-state cache. newplan.md P6.
        if self.is_hybrid:
            cache_class = ExLlamaV2Cache_Hybrid
            # NemoChonk GDP needs the Householder-expanded conv channels + DSA indexer
            # keys (ExLlamaV2Cache_Nemo); the generic Hybrid cache uses the GDN conv
            # formula (2k+v) and mismatches the GDP conv staging (k+k*hh+v*hh).
            if getattr(self.config.arch.lm, "nemochonk", False) and ExLlamaV2Cache_Nemo is not None:
                cache_class = ExLlamaV2Cache_Nemo
            # Qwen3.8-Flash-Next adds indexer keys + PLE conv state (P7).
            elif getattr(self.config.arch.lm, "hc_residual", False) and ExLlamaV2Cache_Qwen4Exp is not None:
                cache_class = ExLlamaV2Cache_Qwen4Exp
            if self.cache_mode != "FP16":
                xlogger.warning("Hybrid models support FP16 cache only; forcing FP16.")
                self.cache_mode = "FP16"

        if self.tp_backend == "mp" and self.use_tp:
            # Multiprocess TP (ReadyArt fork): one worker process per GPU.
            # The parent only holds the master rank's shard; all forwards are
            # collectives driven through TPProcessGroup.
            xlogger.info("Loading with multiprocess tensor parallel (fork mp backend)")

            gpu_split = self.gpu_split
            if not gpu_split:
                gpu_split = [
                    round(torch.cuda.get_device_properties(i).total_memory / 1024**3 - 1.0, 2)
                    for i in range(torch.cuda.device_count())
                ]
                xlogger.info(f"MP auto GPU split (GB): {gpu_split}")

            self.tp_group = TPProcessGroup(
                self.config.model_dir,
                gpu_split,
                max_seq_len=self.config.max_seq_len,
                cache_tokens=self.cache_size,
                cache_base_name=("ExLlamaV2Cache_Nemo"
                                 if getattr(self.config.arch.lm, "nemochonk", False)
                                 else "ExLlamaV2Cache_Qwen4Exp"
                                 if getattr(self.config.arch.lm, "hc_residual", False)
                                 else "ExLlamaV2Cache_Hybrid") if self.is_hybrid
                else ("ExLlamaV2Cache_SWA" if self.is_swa else "ExLlamaV2Cache"),
                # Multi-batch cache rows for a real MTP drafter OR the no-drafter
                # (draft_mode: disabled) NullMTPDrafter batch path; otherwise 1.
                max_batch=self.max_batch_size if (
                    self.use_mtp or self.draft_mode == "disabled") else 1,
                max_input_len=self.config.max_input_len,
                swa_prefill_tile=self.config.swa_prefill_tile,
            )
            self.tp_group.start()
            self.model = self.tp_group.model
            self.cache = self.tp_group.cache

            # Sync the load-time prefill headroom guard's capped pool depth back into
            # the container so the scheduler admits jobs against the REAL capacity
            # (otherwise it would over-admit past the capped pool). See cache.py
            # ExLlamaV2Cache_Paged headroom guard.
            _eff_pool = getattr(self.cache, "pool_tokens", None)
            _eff_seq = getattr(self.cache, "max_seq_len", None)
            if _eff_pool and _eff_pool < self.cache_size:
                xlogger.warning(
                    f"KV pool capped to {_eff_pool} tokens by prefill headroom guard "
                    f"(requested {self.cache_size}); limiting cache_size."
                )
                self.cache_size = _eff_pool
            if _eff_seq and _eff_seq < self.config.max_seq_len:
                xlogger.warning(
                    f"Prefill headroom guard limited max_seq_len to {_eff_seq} "
                    f"(requested {self.config.max_seq_len})."
                )
                self.config.max_seq_len = _eff_seq

            # Workers load synchronously inside start(); report a single step
            if progress_callback:
                yield from progress_callback(0, 1)
                yield from progress_callback(1, 1)
            else:
                yield 0, 1
                yield 1, 1
        else:
            self.model = ExLlamaV2(self.config)
            xlogger.info("Loading model: " + self.config.model_dir)

            # Load model with manual split
            # Entrypoint for single GPU users
            if self.use_tp:
                xlogger.info("Loading with tensor parallel")

                # GPU split must be None if the array is empty
                # Otherwise the TP loader fails
                for value in self.model.load_tp_gen(
                    self.gpu_split or None,
                    callback_gen=progress_callback,
                    expect_cache_base=cache_class,
                    expect_cache_tokens=self.cache_size,
                ):
                    if value:
                        yield value
            elif not self.gpu_split_auto:
                xlogger.info("Loading with a manual GPU split (or a one GPU setup)")

                for value in self.model.load_gen(
                    self.gpu_split,
                    callback_gen=progress_callback,
                ):
                    if value:
                        yield value

            # Create the model cache
            self.cache = self.create_cache(
                cache_class=cache_class,
                autosplit=self.gpu_split_auto,
                use_tp=self.use_tp,
                model=self.model,
            )

            # Load model with autosplit (without TP)
            if self.gpu_split_auto and not self.use_tp:
                xlogger.info("Loading with autosplit")

                for value in self.model.load_autosplit_gen(
                    self.cache,
                    reserve_vram=autosplit_reserve,
                    last_id_only=True,
                    callback_gen=progress_callback,
                ):
                    if value:
                        yield value

            # Test VRAM allocation with a full-length forward pass
            input_ids = torch.zeros((1, self.config.max_input_len), dtype=torch.long)
            self.model.forward(input_ids, cache=self.cache, preprocess_only=True)

        # Fork drafter (ReadyArt): single-device model in the parent process.
        # MTP assistant cross-attends to the target's K/V (single-GPU, SP, MP);
        # DFlash conditions on the target's aux hidden states (MP only).
        if self.use_builtin_mtp:
            # Built-in MTP: drafter weights live in the target checkpoint (mtp.*).
            # Qwen3.5/Qwen3.8-27B (P6) and Qwen3.8-Flash-Next (P7). On the MP path
            # the drafter runs on the master rank behind BuiltinMTPMPAdapter; the
            # target's GDN/PLE verify state is staged and restored by the
            # distributed rewind. Single-process TP is not implemented yet.
            # Window from config (the assistant branch above doesn't run for built-in);
            # W=3 is the proven throughput sweet spot.
            self.mtp_window = unwrap(getattr(self, "_draft_window_cfg", None), 3)
            _hc = getattr(self.config.arch.lm, "hc_residual", False)
            _nemo = getattr(self.config.arch.lm, "nemochonk", False)
            if _nemo:
                _cls = NemoChonkMTPDrafter
            else:
                _cls = Qwen4ExpMTPDrafter if _hc else Qwen35MTPDrafter
            if self.use_tp and self.tp_group is None:
                xlogger.warning(
                    "Built-in MTP supports single-GPU / autosplit / MP; "
                    "disabling drafting for single-process TP."
                )
                self.use_mtp = False
                self.use_builtin_mtp = False
                self.mtp_drafter = None
            elif _cls is None or (self.tp_group is not None and BuiltinMTPMPAdapter is None):
                xlogger.warning("Built-in MTP requires the ReadyArt exllamav2 fork. Disabling.")
                self.use_mtp = False
                self.use_builtin_mtp = False
                self.mtp_drafter = None
            else:
                try:
                    _dkw = dict(
                        device=self.draft_device,
                        num_draft_tokens=self.mtp_window,
                        max_seq_len=self.config.max_seq_len,
                    )
                    if not _hc:
                        _dkw["max_batch"] = self.max_batch_size or 1
                        _dkw["sparse_head_columns"] = getattr(self, "_sparse_head_cfg", 0)
                    if os.environ.get("EXL2_VRAM_TRACE", "1") != "0":
                        _mb = lambda n: n / 1024 ** 2
                        _per = " ".join(f"dev{i}={_mb(torch.cuda.memory_allocated(i)):.0f}"
                                        for i in range(torch.cuda.device_count()))
                        print(f"[vram] pre-drafter master torch alloc MiB: {_per} "
                              f"(reserved dev0={_mb(torch.cuda.memory_reserved(0)):.0f})",
                              flush=True)
                    _drafter = _cls(self.model, **_dkw)
                    if self.tp_group is not None:
                        self.mtp_drafter = BuiltinMTPMPAdapter(_drafter, self.tp_group)
                        self.tp_group.enable_mtp(self.mtp_drafter, num_draft_tokens=self.mtp_window)
                        xlogger.info(
                            f"Built-in MTP drafter ready on MP (window {self.mtp_window}, "
                            f"{'Qwen4-Exp' if _hc else 'Qwen3.5'} chain)."
                        )
                    else:
                        self.mtp_drafter = _drafter
                        xlogger.info(f"Built-in MTP drafter ready (window {self.mtp_window}).")
                    self.config.max_output_len = max(16, self.mtp_window + 1)
                except Exception as ex:
                    xlogger.warning(f"Failed to initialize built-in MTP drafter ({ex}). Disabling.")
                    if os.environ.get("EXL2_VRAM_TRACE", "1") != "0":
                        _mb = lambda n: n / 1024 ** 2
                        _per = " ".join(f"dev{i}={_mb(torch.cuda.memory_allocated(i)):.0f}"
                                        for i in range(torch.cuda.device_count()))
                        print(f"[vram] drafter-init FAILED; master torch alloc MiB: {_per} "
                              f"(reserved dev0={_mb(torch.cuda.memory_reserved(0)):.0f})",
                              flush=True)
                        if os.environ.get("EXL2_VRAM_CENSUS", "0") == "1":
                            groups = {}
                            for obj in gc.get_objects():
                                try:
                                    if torch.is_tensor(obj) and obj.is_cuda \
                                            and obj.device.index == (self.draft_device or 0):
                                        key = (str(obj.dtype), tuple(obj.shape))
                                        g = groups.setdefault(key, [0, 0])
                                        g[0] += 1
                                        g[1] += obj.numel() * obj.element_size()
                                except Exception:
                                    pass
                            top = sorted(groups.items(), key=lambda kv: -kv[1][1])[:30]
                            print("[vram] drafter-device live-tensor census (top 30 by bytes):",
                                  flush=True)
                            for (dt, shp), (n, b) in top:
                                print(f"  {dt:>14} {str(shp):>34} x{n:<4} {_mb(b):9.1f} MiB",
                                      flush=True)
                    self.mtp_drafter = None
                    if self.tp_group is not None:
                        try:
                            self.tp_group.disable_mtp()
                        except Exception as _ce:
                            xlogger.warning(f"drafter cleanup after init failure: {_ce}")
                    self.use_mtp = False
                    self.use_builtin_mtp = False
        elif self.use_mtp:
            xlogger.info(
                f"Loading {'DFlash' if self.use_dflash else ('EAGLE' if self.use_eagle else 'MTP')} "
                f"drafter: {self.draft_model_dir}"
            )
            def _build_drafter(dev):
                # MP: the drafter's target must be the process group itself so
                # gathers / aux states go through the worker pipes.
                drafter_target = self.tp_group if self.tp_group is not None else self.model
                sparse_cols = getattr(self, "_sparse_head_cfg", 0)
                if self.use_eagle:
                    # EAGLE (Mistral Medium 3.5): own per-row KV + shifted EAGLE
                    # pairing; rides the built-in-MTP MP adapter (no target-KV
                    # shadow). Reads embed/head/norm from the master's modules,
                    # weights from the Mistral-native draft checkpoint.
                    _drafter = EagleMistralDrafter(
                        self.model,
                        str(self.draft_model_dir.resolve()),
                        device=dev,
                        num_draft_tokens=self.mtp_window,
                        max_seq_len=self.config.max_seq_len,
                        max_batch=self.max_batch_size or 1,
                        sparse_head_columns=sparse_cols,
                    )
                    if self.tp_group is not None:
                        self.mtp_drafter = BuiltinMTPMPAdapter(_drafter, self.tp_group)
                        self.tp_group.enable_mtp(self.mtp_drafter, num_draft_tokens=self.mtp_window)
                    else:
                        self.mtp_drafter = _drafter
                    self.config.max_output_len = max(16, self.mtp_window + 1)
                elif self.use_dflash:
                    self.mtp_drafter = DFlashDrafter(
                        drafter_target,
                        str(self.draft_model_dir.resolve()),
                        device=dev,
                        num_draft_tokens=self._draft_window_cfg,
                        sparse_head_columns=sparse_cols,
                    )
                    # The checkpoint's block_size resolves the actual window.
                    self.mtp_window = self.mtp_drafter.num_draft_tokens
                    self.config.max_output_len = max(16, self.mtp_window + 1)
                else:
                    self.mtp_drafter = Gemma4AssistantDrafter(
                        drafter_target,
                        str(self.draft_model_dir.resolve()),
                        device=dev,
                        num_draft_tokens=self.mtp_window,
                        sparse_head_columns=sparse_cols,
                    )
                if self.tp_group is not None and not self.use_eagle:
                    self.tp_group.enable_mtp(self.mtp_drafter, num_draft_tokens=self.mtp_window)

            try:
                try:
                    _build_drafter(self.draft_device)
                except Exception as ex:
                    # OOM on the configured device (GPU0 carries the master-rank
                    # extras: replicated KV + embed/head shards + worker contexts):
                    # clean the partial allocations and retry ONCE on the GPU with
                    # the most free VRAM. Without this the drafter dies silently ->
                    # use_mtp False -> max_batch falls to 1 (the "0/1 activity
                    # despite batch 4" report, 2026-12-21). Success on the
                    # configured device keeps it unchanged.
                    if "out of memory" not in str(ex).lower():
                        raise
                    if self.tp_group is not None:
                        try:
                            self.tp_group.disable_mtp()
                        except Exception:
                            pass
                    best, best_free = None, -1
                    for d in range(torch.cuda.device_count()):
                        f, _t = torch.cuda.mem_get_info(d)
                        if f > best_free:
                            best, best_free = d, f
                    if best is None or best == self.draft_device:
                        raise
                    xlogger.warning(
                        f"Drafter OOM on cuda:{self.draft_device}; retrying on cuda:{best} "
                        f"({best_free / 2**30:.1f} GiB free)."
                    )
                    self.draft_device = best
                    _build_drafter(best)
            except Exception as ex:
                xlogger.warning(
                    f"Failed to initialize the "
                    f"{'DFlash' if self.use_dflash else ('EAGLE' if self.use_eagle else 'MTP')} "
                    f"drafter ({ex}). Disabling drafting."
                )
                self.mtp_drafter = None
                # Free the drafter's partial GPU allocations (weights + full lm_head
                # copy assembled before the KV OOM). enable_mtp registered the drafter
                # on tp_group, which keeps it resident otherwise -> GPU0 stays full ->
                # first long prefill OOMs (2026-12-20 crash). See TPProcessGroup.disable_mtp.
                if self.tp_group is not None:
                    try:
                        self.tp_group.disable_mtp()
                    except Exception as _ce:
                        xlogger.warning(f"drafter cleanup after init failure: {_ce}")
                self.use_mtp = False
                self.use_dflash = False
                self.use_eagle = False
                self.fork_mode = self.tp_backend in ("sp", "mp")
        else:
            # No drafter (draft_mode: disabled). Keep MP + prompt cache (V1/V2)
            # alive WITHOUT loading a draft model: a weightless NullMTPDrafter satisfies
            # the scheduler/driver protocol at W=0 (decode-only rounds, the same
            # shape the acceptance bypass uses), so prompt cache still saves/restores
            # target KV. No weights, no draft KV -> no VRAM cost. Attaches at ANY batch
            # size when a prompt-cache tier is configured (batch>1 slot scheduler, or
            # batch==1 sequential MP+MTP path with graphs + paged-pool V2); also at
            # batch>1 without a tier. Otherwise the plain sequential path is unchanged.
            _cache_tier_on = (self.prompt_cache_offload
                              or bool(self.prompt_cache_disk_path)
                              or bool(self.prompt_cache_v2_metadata_path
                                      and self.prompt_cache_v2_data_path))
            if (self.draft_mode == "disabled" and self.tp_group is not None
                    and ((self.max_batch_size or 1) > 1 or _cache_tier_on)
                    and BuiltinMTPMPAdapter is not None):
                try:
                    from exllamav2.mtp_builtin_mp import NullMTPDrafter
                    _null = NullMTPDrafter(self.config.hidden_size)
                    self.mtp_drafter = BuiltinMTPMPAdapter(_null, self.tp_group)
                    self.mtp_window = 0
                    self.tp_group.enable_mtp(self.mtp_drafter, num_draft_tokens=0)
                    xlogger.info(
                        "No drafter: MP + prompt cache enabled via weightless "
                        f"null drafter (decode-only, W=0; max_batch={self.max_batch_size or 1}; "
                        "no draft VRAM)."
                    )
                except Exception as ex:
                    xlogger.warning(f"Null-drafter batch/cache init failed ({ex}); "
                                    "falling back to sequential.")
                    self.mtp_drafter = None
                    if self.tp_group is not None:
                        try:
                            self.tp_group.disable_mtp()
                        except Exception:
                            pass

    # TODO: Maybe make a wrapper class with an ID instead of a utility function
    def get_cache_class(self, cache_mode: str):
        """Utility function to get a cache class based on user preference."""

        match cache_mode:
            case "Q4":
                return ExLlamaV2Cache_Q4
            case "Q6":
                return ExLlamaV2Cache_Q6
            case "Q8":
                return ExLlamaV2Cache_Q8
            case _:
                return ExLlamaV2Cache

    def create_cache(
        self,
        cache_class: ExLlamaV2CacheBase,
        autosplit: bool,
        use_tp: bool,
        model: ExLlamaV2,
    ):
        """Utility function to create a model cache."""

        if use_tp:
            return ExLlamaV2Cache_TP(
                model,
                base=cache_class,
                max_seq_len=self.cache_size,
                batch_size=1,
            )
        else:
            return cache_class(
                model,
                max_seq_len=self.cache_size,
                lazy=autosplit,
                batch_size=1,
            )

    async def create_generator(self):
        """Create and save a Exllama generator class."""

        # A dead TP worker process cannot be revived by a new scheduler: the
        # group's workers / NCCL state are gone, and reusing the group FATALs
        # every later request (BrokenPipe cascade, 2026-11-26 server.log).
        # Recover through a full model reload instead. Skip while the load lock
        # is held (load_gen calls us mid-load; a load failure surfaces there).
        if (self.fork_mode and self.tp_group is not None
                and not self.load_lock.locked()
                and not self.tp_group.workers_alive()):
            asyncio.ensure_future(self._recover_dead_tp_group())
            return

        try:
            # Don't acquire locks unless a model is loaded
            if self.loaded:
                await self.load_lock.acquire()

                # Immediately cancel all jobs
                await self.wait_for_jobs(skip_wait=True)

            # Tear down the OLD generator before replacing it (crash.txt CRASH 2):
            # its scheduler task and job/driver references must drop while the MP
            # workers are still alive -- worker-shared (shm) tensors freed later on
            # the event loop abort the process ("could not unlink the shared memory
            # file"). close() aborts jobs and stops the scheduler; the tp_group and
            # workers are shared with the new generator and stay up.
            old_gen = getattr(self, "generator", None)
            if old_gen is not None:
                _close = getattr(old_gen, "close", None)
                if _close is not None:
                    # BOUNDED teardown. close() awaits the old scheduler task; if that
                    # scheduler is stuck on a dead/stalled worker (exactly when a fatal
                    # triggers recreation) an unbounded await wedges recreation forever
                    # -> every later request queues until the client times out and
                    # disconnects (0-token aborts). The original code never waited.
                    # shield() keeps close() running on timeout (so it still stops the
                    # scheduler / frees shm refs) without blocking the new generator.
                    try:
                        await asyncio.wait_for(asyncio.shield(_close()), timeout=10)
                    except asyncio.TimeoutError:
                        xlogger.warning(
                            "Old generator close timed out (stuck scheduler?); "
                            "continuing recreation, teardown finishes in background."
                        )
                    except Exception as e:
                        xlogger.warning(f"Old generator close failed: {e}")
                self.generator = None
                import gc
                gc.collect()

            # Create new generator
            from common.tabby_config import config as _tabby_cfg
            if self.fork_mode:
                # Fork TP/MTP paths: streaming-generator-based async wrapper
                # (single job at a time), see backends/exllamav2/fork_generator.py
                self.generator = ExLlamaV2ForkGeneratorAsync(
                    model=self.model,
                    cache=self.cache,
                    tokenizer=self.tokenizer,
                    tp_group=self.tp_group,
                    mtp_drafter=self.mtp_drafter,
                    mtp_window=self.mtp_window,
                    max_batch=self.max_batch_size,
                    prompt_cache_offload=self.prompt_cache_offload,
                    prompt_cache_ram_limit_mb=self.prompt_cache_ram_limit_mb,
                    prompt_cache_disk_path=self.prompt_cache_disk_path,
                    prompt_cache_disk_limit_mb=self.prompt_cache_disk_limit_mb,
                    prompt_cache_v2_metadata_path=self.prompt_cache_v2_metadata_path,
                    prompt_cache_v2_data_path=self.prompt_cache_v2_data_path,
                    prompt_cache_v2_limit_mb=self.prompt_cache_v2_limit_mb,
                    priority_queue=self.priority_queue,
                    batch_window_ms=self.batch_window_ms,
                    batch_window_max_tokens=self.batch_window_max_tokens,
                    priority_max_wait_ms=self.priority_max_wait_ms,
                    reprocess_min_tokens=self.reprocess_min_tokens,
                    reprocess_strikes=self.reprocess_strikes,
                    reprocess_window_s=self.reprocess_window_s,
                    reprocess_hold_ms=self.reprocess_hold_ms,
                    reprocess_max_wait_ms=self.reprocess_max_wait_ms,
                    max_reprocess_tokens=self.max_reprocess_tokens,
                    priority_preempt=self.priority_preempt,
                    bn_max_inflight=int(getattr(_tabby_cfg.beavernet, "max_inflight", 0) or 0),
                )
            else:
                self.generator = ExLlamaV2DynamicGeneratorAsync(
                    model=self.model,
                    cache=self.cache,
                    draft_model=self.draft_model,
                    draft_cache=self.draft_cache,
                    tokenizer=self.tokenizer,
                    max_batch_size=self.max_batch_size,
                    paged=self.paged,
                )

            # Update the state of the container var
            if self.max_batch_size is None:
                self.max_batch_size = self.generator.generator.max_batch_size
        finally:
            # This means the generator is being recreated
            # The load lock is already released in the load function
            if self.loaded:
                self.load_lock.release()

                async with self.load_condition:
                    self.load_condition.notify_all()

    async def _recover_dead_tp_group(self):
        """A TP worker process died (host OOM-kill, native crash). The dead group
        cannot be reused by a recreated scheduler -- reload the model through the
        same path as a model swap (unload + load_model_gen rebuilds the container,
        respawns the workers and reloads the shards). Guarded so concurrent FATALs
        trigger a single reload. In-flight requests are aborted; new requests wait
        on the load lock / get a clean 'model is being unloaded' error meanwhile."""
        if self._tp_recovering:
            return
        self._tp_recovering = True
        try:
            xlogger.error(
                "TP worker process died -- reloading the model to recover "
                "(in-flight requests are aborted)."
            )
            from common.model import unload_model, load_model_gen
            model_dir = self.model_dir
            kwargs = dict(self._load_kwargs or {})
            await unload_model(skip_wait=True)
            async for _ in load_model_gen(model_dir, **kwargs):
                pass
            xlogger.info("Model reloaded after TP worker death.")
        except Exception:
            import traceback as _tb
            xlogger.error(
                "Automatic reload after TP worker death FAILED -- "
                "please restart the server.\n" + _tb.format_exc()
            )
        finally:
            self._tp_recovering = False

    async def requantize_layers(self, spec: dict):
        """Per-layer on-demand weight requantization (hot swap). Runs only while
        the model is IDLE (no active jobs): requantizing frees graph-baked weight
        addresses, so an in-flight forward would read freed memory. MP broadcasts
        the identical spec to every rank; each releases its TP graphs (recapture)."""
        if not self.loaded or self.model is None:
            raise RuntimeError("requant: no model loaded")
        if self.active_job_ids:
            raise RuntimeError(
                "requant: model is busy (active generation); retry when idle")
        target = self.tp_group if self.tp_group is not None else self.model
        if not hasattr(target, "requantize_layers"):
            raise RuntimeError("requant: backend does not support requantization")
        async with self.load_lock:
            if self.active_job_ids:
                raise RuntimeError("requant: model became busy; retry when idle")
            report = await asyncio.to_thread(target.requantize_layers, spec)
        return report

    def get_loras(self):
        """Convenience function to get all loras."""

        return unwrap(self.generator.generator.current_loras, [])

    async def load_loras(self, lora_directory: pathlib.Path, **kwargs):
        """Load loras."""

        loras = unwrap(kwargs.get("loras"), [])
        _mp = self.tp_backend == "mp"
        # Per-LoRA answer-channel prefill: some tunes write their reply INSIDE the
        # thought channel and never open the answer channel, so the user sees reasoning
        # and no reply. With this set, the Muse generation prompt is prefilled with the
        # ANSWER recipient instead of the thought recipient, so generation starts in the
        # answer channel. Applies when ANY loaded adapter requests it.
        self.lora_force_answer_channel = any(
            unwrap(l.get("force_answer_channel"), False) for l in loras
        )
        # Keep thinking, but guarantee the transition out of it: some tunes write the
        # reply inside the thought channel and end the turn there, so the user sees the
        # answer in the Thinking panel and no reply. This arms the reasoning-budget
        # forcing at N thought tokens, which injects closer + the answer recipient
        # (reasoning_answer_tag) so generation continues in the ANSWER channel. Unlike
        # force_answer_channel this PRESERVES thinking. 0 = off. Max across adapters.
        self.lora_force_thought_transition = max(
            [int(unwrap(l.get("force_thought_transition"), 0) or 0) for l in loras] or [0]
        )

        try:
            await self.load_lock.acquire()

            # Wait for existing generation jobs to finish
            await self.wait_for_jobs(kwargs.get("skip_wait"))

            loras_to_load: List[ExLlamaV2Lora] = []
            mp_specs: List[tuple] = []
            success: List[str] = []
            failure: List[str] = []

            for lora in loras:
                lora_name = lora.get("name")
                lora_scaling = unwrap(lora.get("scaling"), 1.0)

                if lora_name is None:
                    xlogger.warning(
                        "One of your loras does not have a name. Please check your "
                        "config.yml! Skipping lora load."
                    )
                    failure.append(lora_name)
                    continue

                xlogger.info(f"Adding lora: {lora_name} at scaling {lora_scaling}")
                lora_path = lora_directory / lora_name

                if _mp:
                    # MP: the adapter loads on EVERY rank via the pipe protocol
                    # (theplan.md §13); routing is per-request by model name.
                    mp_specs.append((lora_name, lora_path, lora_scaling))
                else:
                    loras_to_load.append(
                        ExLlamaV2Lora.from_directory(self.model, lora_path, lora_scaling)
                    )
                xlogger.info(f"Lora successfully added: {lora_name}")
                success.append(lora_name)

            if _mp:
                self.generator.generator.load_loras_mp(mp_specs)
            else:
                self.generator.generator.set_loras(loras_to_load)
            from common.tabby_config import config as _tabby_config
            if _tabby_config.lora.per_request_routing:
                xlogger.info("All loras successfully loaded (per-request routing by model name)")
            else:
                xlogger.info(
                    "All loras successfully loaded onto the main model "
                    "(combine mode: all adapters active at their scaling)"
                )

            # Return success and failure names
            return {"success": success, "failure": failure}
        finally:
            self.load_lock.release()

            async with self.load_condition:
                self.load_condition.notify_all()

    async def unload(self, loras_only: bool = False, **kwargs):
        """Free all VRAM resources used by the model (and loras)."""

        # Shutdown immediately unloads and bypasses all locks
        do_shutdown = kwargs.get("shutdown")

        try:
            if not do_shutdown:
                await self.load_lock.acquire()

                # Wait for other jobs to finish
                await self.wait_for_jobs(kwargs.get("skip_wait"))

            # Delete references held in the grammar module
            clear_grammar_func_cache()

            # Clear the image embedding cache
            clear_image_embedding_cache()

            # Unload LoRAs
            if self.generator and self.generator.generator.current_loras:
                for lora in self.generator.generator.current_loras:
                    lora.unload()

                self.generator.generator.set_loras([])

            # Unload the entire model if not just unloading loras
            if not loras_only:
                # Server SHUTDOWN: flush the entire live prompt cache to the
                # persistent disk tier BEFORE the MP workers die (the flush
                # packs VRAM rows through the worker pipes). Model change / API
                # unload skips this -- the disk index restore drops invalidated
                # lineages on the next load anyway.
                if do_shutdown and self.generator is not None:
                    _flush = getattr(self.generator, "flush_prompt_cache_to_disk", None)
                    if _flush is not None:
                        try:
                            await _flush()
                        except Exception as ex:
                            xlogger.warning(
                                f"Prompt-cache shutdown flush failed: "
                                f"{type(ex).__name__}: {ex}"
                            )

                # Shut down MP worker processes before freeing the master shard
                if self.tp_group is not None:
                    self.tp_group.close()
                    self.tp_group = None

                if self.model:
                    self.model.unload()
                self.model = None

                self.mtp_drafter = None

                if self.vision_model:
                    self.vision_model.unload()

                self.vision_model = None

                if self.draft_model:
                    self.draft_model.unload()
                self.draft_model = None

                self.config = None
                self.cache = None
                self.tokenizer = None

                # Cleanup the generator from any pending jobs. BOUNDED teardown
                # (mirrors create_generator): close() awaits the scheduler task,
                # which may be wedged in a blocking NCCL collective on a desynced/
                # dead group -- exactly when a fatal triggers recovery. An unbounded
                # await here hangs _recover_dead_tp_group forever (the 2026-12-20
                # zombie: master holds VRAM, workers dead, no reload). shield() keeps
                # close() running in background on timeout so recovery still proceeds.
                if self.generator is not None:
                    _close = self.generator.close
                    try:
                        await asyncio.wait_for(asyncio.shield(_close()), timeout=10)
                    except asyncio.TimeoutError:
                        xlogger.warning(
                            "Generator close timed out during unload (stuck scheduler?); "
                            "continuing teardown/reload, close finishes in background."
                        )
                    except Exception as e:
                        xlogger.warning(f"Generator close failed during unload: {e}")
                    self.generator = None

                # Set all model state variables to False
                self.loaded = False

            gc.collect()
            torch.cuda.empty_cache()

            xlogger.info("Loras unloaded." if loras_only else "Model unloaded.")
        finally:
            if not do_shutdown:
                self.load_lock.release()

                async with self.load_condition:
                    self.load_condition.notify_all()

    def encode_tokens(self, text: str, **kwargs):
        """Wrapper to encode tokens from a text string."""

        mm_embeddings: MultimodalEmbeddingWrapper = kwargs.get("embeddings")
        mm_embeddings_content = mm_embeddings.content if mm_embeddings else []

        return (
            self.tokenizer.encode(
                text,
                add_bos=unwrap(kwargs.get("add_bos_token"), self.hf_model.add_bos_token()),
                encode_special_tokens=unwrap(kwargs.get("encode_special_tokens"), True),
                embeddings=mm_embeddings_content,
            )
            .flatten()
            .tolist()
        )

    def decode_tokens(self, ids: List[int], **kwargs):
        """Wrapper to decode tokens from a list of IDs"""

        ids = torch.tensor([ids])
        return self.tokenizer.decode(
            ids,
            decode_special_tokens=unwrap(kwargs.get("decode_special_tokens"), True),
        )[0]

    def get_special_tokens(self):
        return {
            "bos_token": self.tokenizer.bos_token,
            "eos_token": self.tokenizer.eos_token,
            "pad_token": self.tokenizer.pad_token,
            "unk_token": self.tokenizer.unk_token,
        }

    def validate_context_length(
        self,
        prompt: str,
        params: BaseSamplerRequest,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    ):
        prompts = [prompt]
        if params.cfg_scale not in [None, 1.0] and self.paged:
            prompts.append(unwrap(params.negative_prompt, self.tokenizer.bos_token))

        context_lengths = [
            len(
                self.encode_tokens(
                    current_prompt,
                    add_bos_token=unwrap(params.add_bos_token, self.hf_model.add_bos_token()),
                    embeddings=mm_embeddings,
                )
            )
            for current_prompt in prompts
        ]
        context_len = max(context_lengths)
        if context_len > self.config.max_seq_len:
            preamble = "Negative prompt" if context_lengths.index(context_len) == 1 else "Prompt"
            raise ContextLengthExceededError(
                f"{preamble} length {context_len} exceeds the available context size "
                f"of {self.config.max_seq_len} tokens"
            )

        # Per-key prompt-context cap (early rejection before the stream commits
        # HTTP 200; the generation path re-checks for non-streaming requests).
        from common import key_limits

        key_limits.check_prompt_size(context_len)

    def get_logprobs(self, token_ids: torch.Tensor, token_probs: torch.Tensor):
        top_tokens = [
            self.tokenizer.extended_id_to_piece.get(
                index, self.tokenizer.get_id_to_piece_list(True)[index]
            )
            for index in token_ids.flatten().tolist()
        ]

        top_values = torch.log(token_probs).flatten().tolist()

        # Cannot return -inf in JSON
        cleaned_values = [-1000 if value == float("-inf") else value for value in top_values]

        return dict(zip_longest(top_tokens, cleaned_values))

    async def generate(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        disconnect_handler: DisconnectHandler = None,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    ):
        """Generate a response to a prompt."""
        generations = []
        async for generation in self.stream_generate(
            request_id,
            prompt,
            params,
            disconnect_handler,
            mm_embeddings,
        ):
            if generation is None:
                continue
            generations.append(generation)

        joined_generation = {
            "request_id": "",
            "text": "",
            "full_text": "",
            "prompt_tokens": 0,
            "gen_tokens": 0,
            "tool_calls": None,
            "offset": [],
            "token_probs": {},
            "logprobs": [],
        }

        if generations:
            # Get finish_reason first and then shift where -1 points to
            if "finish_reason" in generations[-1]:
                finish_chunk = generations.pop()
                joined_generation = {**joined_generation, **finish_chunk}
                joined_generation["text"] = joined_generation.get("full_text", "")
            else:
                joined_generation["finish_reason"] = "stop"

        if len(generations) > 0:
            for generation in generations:
                joined_generation["offset"].append(unwrap(generation.get("offset"), -1))
                joined_generation["token_probs"].update(unwrap(generation.get("token_probs"), {}))

                # Include empty logprob dicts for index preservation
                joined_generation["logprobs"].append(unwrap(generation.get("logprobs"), {}))

            joined_generation["prompt_tokens"] = unwrap(generations[-1].get("prompt_tokens"), 0)
            joined_generation["generated_tokens"] = unwrap(
                generations[-1].get("generated_tokens"), 0
            )

        return joined_generation

    async def stream_generate(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        disconnect_handler: DisconnectHandler = None,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
        filter_trigger: str = None,
    ):
        try:
            # Wait for load lock to be freed before processing
            # Mainly used for loras and other operations where the class is available
            async with self.load_condition:
                await self.load_condition.wait_for(lambda: not self.load_lock.locked())

            # If the model is being unloaded, don't accept new requests
            if not self.loaded:
                raise RuntimeError(
                    "Model is being unloaded. Cannot process new generation requests."
                )

            # Mark that the job is running
            self.active_job_ids[request_id] = None

            # Yield from the internal generator
            async for generation_chunk in self.generate_gen(
                request_id=request_id,
                prompt=prompt,
                params=params,
                disconnect_handler=disconnect_handler,
                mm_embeddings=mm_embeddings,
            ):
                yield generation_chunk
        finally:
            # Clean up and remove the job from active IDs
            del self.active_job_ids[request_id]

    def check_unsupported_settings(self, params: BaseSamplerRequest):
        """
        Check and warn the user if a sampler is unsupported.

        Meant for dev wheels!
        """

        return params

    def assign_gen_params(
        self,
        params: BaseSamplerRequest,
        gen_settings: ExLlamaV2Sampler.Settings,
        grammar_handler: ExLlamaV2Grammar,
        skip_filters: bool = False,
    ):
        # Apply settings
        gen_settings.seed = params.seed
        gen_settings.temperature = params.temperature
        gen_settings.temperature_last = params.temperature_last
        gen_settings.smoothing_factor = params.smoothing_factor
        gen_settings.top_k = params.top_k
        gen_settings.top_p = params.top_p
        gen_settings.top_a = params.top_a
        gen_settings.min_p = params.min_p
        gen_settings.tfs = params.tfs
        gen_settings.typical = params.typical
        gen_settings.mirostat = params.mirostat_mode == 2
        gen_settings.skew = params.skew

        # XTC
        if params.xtc_probability > 0.0:
            gen_settings.xtc_probability = params.xtc_probability

            # 0.1 is the default for this value
            gen_settings.xtc_threshold = params.xtc_threshold

        # DynaTemp settings
        max_temp = params.max_temp
        min_temp = params.min_temp

        if params.max_temp > params.min_temp:
            gen_settings.max_temp = max_temp
            gen_settings.min_temp = min_temp
            gen_settings.temp_exponent = params.temp_exponent
        else:
            # Force to default values
            gen_settings.max_temp = 1.0
            gen_settings.min_temp = 1.0
            gen_settings.temp_exponent = 1.0

        # Warn if max/min temp values are > 0
        # and if they're less than or equal to each other
        if max_temp < min_temp or (1 not in {min_temp, max_temp} and max_temp == min_temp):
            xlogger.warning("Max temp is less than or equal to min temp, skipping DynaTemp.")

        # Default tau and eta fallbacks don't matter if mirostat is off
        gen_settings.mirostat_tau = params.mirostat_tau
        gen_settings.mirostat_eta = params.mirostat_eta

        # Penalties
        gen_settings.token_repetition_penalty = params.repetition_penalty
        gen_settings.token_frequency_penalty = params.frequency_penalty
        gen_settings.token_presence_penalty = params.presence_penalty

        # Applies for all penalties despite being called token_repetition_range
        gen_settings.token_repetition_range = unwrap(params.penalty_range, self.config.max_seq_len)

        # Always make sure the fallback is 0 if range < 0
        # It's technically fine to use -1, but this just validates the passed
        # fallback
        # Always default to 0 if something goes wrong
        if gen_settings.token_repetition_range < 0:
            fallback_decay = 0
        else:
            fallback_decay = gen_settings.token_repetition_range
        gen_settings.token_repetition_decay = coalesce(params.repetition_decay, fallback_decay, 0)

        # DRY options
        dry_multiplier = params.dry_multiplier

        # < 0 = disabled
        if dry_multiplier > 0:
            gen_settings.dry_multiplier = dry_multiplier
            gen_settings.dry_allowed_length = params.dry_allowed_length
            gen_settings.dry_base = params.dry_base

            # Exl2 has dry_range as 0 for unlimited unlike -1 for penalty_range
            # Use max_seq_len as the fallback to stay consistent
            gen_settings.dry_range = unwrap(params.dry_range, self.config.max_seq_len)

            # Tokenize sequence breakers
            if params.dry_sequence_breakers:
                gen_settings.dry_sequence_breakers = {
                    self.encode_tokens(s)[-1] for s in params.dry_sequence_breakers
                }

        # Grammar/schema filters: built here only for callers that do NOT use
        # the off-loop path. generate_gen passes skip_filters=True and awaits
        # _build_grammar_filters in a worker thread instead -- the kbnf compiler
        # can spin for minutes on a legal schema, and running it on the event
        # loop wedges the whole server (BUG 123).
        if not skip_filters:
            self._build_grammar_filters(params, grammar_handler)

        # Speculative Ngram
        if self.use_mtp and params.speculative_ngram:
            xlogger.warning(
                "speculative_ngram is ignored while MTP drafting is active."
            )
        self.generator.speculative_ngram = params.speculative_ngram

        # Override sampler settings for temp = 0
        if gen_settings.temperature == 0:
            gen_settings.temperature = 1.0
            gen_settings.top_k = 1
            gen_settings.top_p = 0
            gen_settings.typical = 0

            xlogger.warning(
                "Temperature is set to 0. Overriding temp, "
                "top_k, top_p, and typical to 1.0, 1, 0, and 0."
            )

        # Set banned tokens
        if params.banned_tokens:
            gen_settings.disallow_tokens(self.tokenizer, params.banned_tokens)

        # Set allowed tokens
        if params.allowed_tokens:
            gen_settings.allow_tokens(self.tokenizer, params.allowed_tokens)

        # Set logit bias
        if params.logit_bias:
            # Create a vocab tensor if it doesn't exist for token biasing
            if gen_settings.token_bias is None:
                padding = -self.tokenizer.config.vocab_size % 32
                gen_settings.token_bias = torch.zeros(
                    (self.tokenizer.config.vocab_size + padding,),
                    dtype=torch.float,
                )

            # Map logits to the tensor with their biases
            for token_id, bias in params.logit_bias.items():
                if 0 <= token_id < len(self.tokenizer.get_id_to_piece_list(True)):
                    gen_settings.token_bias[token_id] = bias
                else:
                    xlogger.warning(
                        f"Logit bias: Token {token_id} not present in the model's vocab. Skipping."
                    )

    def _build_grammar_filters(
        self,
        params: BaseSamplerRequest,
        grammar_handler: ExLlamaV2Grammar,
        prompt: str = None,
    ):
        """Compile the request's grammar/schema filters. Runs in a worker thread
        (see generate_gen): the kbnf compiler releases the GIL, so a slow build
        here cannot wedge the event loop."""

        # Thought-phase gate: with a reasoning channel configured, structured
        # output constrains only the ANSWER -- the grammar stays inert while the
        # model thinks (masking thought tokens with a JSON grammar forces the
        # model off-distribution and collapses generation into repetition loops).
        gate = None
        if (
            prompt is not None
            and self.reasoning
            and self.reasoning_start_token
            and self.reasoning_end_token
            and os.environ.get("TABBY_THOUGHT_GRAMMAR_GATE", "on").lower()
            not in ("0", "off", "false", "no")
        ):
            gate = make_thought_gate(
                prompt, self.tokenizer,
                self.reasoning_start_token, self.reasoning_end_token,
                self.reasoning_suppress_header,
                muse_channel=self.is_muse,
            )

        if params.json_schema:
            grammar_handler.add_json_schema_filter(
                params.json_schema, self.model, self.tokenizer, thought_gate=gate)

        if params.regex_pattern:
            grammar_handler.add_regex_filter(
                params.regex_pattern, self.model, self.tokenizer, thought_gate=gate)

        if params.grammar_string:
            grammar_handler.add_kbnf_filter(
                params.grammar_string, self.model, self.tokenizer, thought_gate=gate)

    # Adds logprobs to a generation chunk
    def handle_logprobs(self, result: dict, generation: dict):
        top_tokens = unwrap(
            result.get("top_k_tokens"),
            torch.empty((1, 0, 1), dtype=torch.long),
        )

        top_probs = unwrap(
            result.get("top_k_probs"),
            torch.empty((1, 0, 1), dtype=torch.float),
        )

        if top_tokens.numel() > 0 and top_probs.numel() > 0:
            logprobs = self.get_logprobs(top_tokens, top_probs)
            generation["logprobs"] = logprobs

            # The first logprob is the selected token prob
            generation["token_probs"] = {
                token: logprobs[token] for token in list(logprobs.keys())[:1]
            }

        # OAI-format content: the chat/completion endpoints consume this field
        # (same translation as the exllamav3 backend). The selected token's own
        # prob comes from the generator when reported (it need not be top-1);
        # tokens with no reported distribution (e.g. budget-forced) are skipped.
        token_ids = result.get("token_ids")
        if token_ids is None or token_ids.numel() == 0:
            return
        sel_probs = result.get("token_probs")      # (1, n) tensor or None
        id_to_piece = self.tokenizer.get_id_to_piece_list(True)
        content = []
        for i in range(token_ids.shape[-1]):
            tid = int(token_ids[0, i].item())
            if sel_probs is not None and sel_probs.numel() > i:
                lp = float(sel_probs[0, i].log().item())
            elif top_tokens.numel() > 0 and top_probs.shape[1] > i:
                lp = float(top_probs[0, i, 0].log().item())
            else:
                continue
            c = ChatCompletionLogprob(
                token=self.tokenizer.extended_id_to_piece.get(tid, id_to_piece[tid]),
                token_id=tid,
                logprob=-1000.0 if lp == float("-inf") else lp,
            )
            if top_tokens.numel() > 0 and top_probs.shape[1] > i:
                c.top_logprobs = [
                    ChatCompletionLogprobLeaf(
                        token=self.tokenizer.extended_id_to_piece.get(t, id_to_piece[t]),
                        token_id=t,
                        logprob=-1000.0 if p == float("-inf") else p,
                    )
                    for t, p in zip(top_tokens[0, i].tolist(),
                                    top_probs[0, i].log().tolist())
                ]
            content.append(c)
        if content:
            generation["logprobs_content"] = content

    # Creates and returns a finish chunk
    def handle_finish_chunk(self, result: dict, request_id: str, full_text: str):
        eos_reason = result.get("eos_reason")

        stop_str = None
        if eos_reason == "max_new_tokens":
            finish_reason = "length"
        else:
            finish_reason = "stop"
            # Grab stop string if stop was the reason
            if eos_reason == "stop_token":
                stop_str = result.get("eos_triggering_token_str")
            elif eos_reason == "stop_string":
                stop_str = result.get("eos_triggering_string")

        # Prompt. Cancelled/aborted jobs yield an eos result with NO metrics fields
        # (fork_generator cancel() / batch shutdown); treat missing values as 0 instead
        # of round(None) -> TypeError, which crashed finalization and recreated the
        # generator, killing EVERY concurrent job (debug900.txt: one disconnect took
        # down all streams).
        prompt_tokens = result.get("prompt_tokens") or 0
        cached_tokens = round(result.get("cached_tokens") or 0, 2)
        prompt_time = round(result.get("time_prefill") or 0, 2)
        prompt_ts = (
            "Indeterminate"
            if prompt_time == 0
            else round((prompt_tokens - cached_tokens) / prompt_time, 2)
        )

        # Generated
        gen_tokens = result.get("new_tokens") or 0
        gen_time = result.get("time_generate") or 0
        gen_ts = "Indeterminate" if gen_time == 0 else round(gen_tokens / gen_time, 2)

        # Queue + Total
        queue_time = result.get("time_enqueued") or 0
        total_time = round(queue_time + prompt_time + gen_time, 2)

        finish_chunk = {
            "request_id": request_id,
            "prompt_tokens": prompt_tokens,
            "prompt_time": round(prompt_time, 2),
            "prompt_tokens_per_sec": prompt_ts,
            "gen_tokens": gen_tokens,
            "gen_time": round(gen_time, 2),
            "gen_tokens_per_sec": gen_ts,
            "total_time": total_time,
            "queue_time": round(queue_time, 2),
            "cached_tokens": cached_tokens,
            "finish_reason": finish_reason,
            "stop_str": stop_str,
            "full_text": full_text,
        }

        # Landing-page live statistics (combined prefill/gen T/s, queue wait,
        # requests/min). Never breaks a generation on stats failure.
        try:
            from common import webstats

            webstats.record_completion(finish_chunk)
        except Exception:
            pass

        # Per-key input-token budget: charge UNCACHED prompt tokens only
        # (cache hits are free). Runs in the request context, so the
        # authenticated key is available.
        try:
            from common import key_limits
            from common.auth import current_api_key

            key_limits.charge_tokens(
                current_api_key.get(), int(max(0, prompt_tokens - cached_tokens))
            )
        except Exception:
            pass

        return finish_chunk

    async def generate_gen(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        disconnect_handler: DisconnectHandler = None,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    ):
        """
        Create generator function for prompt completion.

        for kwargs, check common/sampling.py
        """

        prompts = [prompt]
        gen_settings = ExLlamaV2Sampler.Settings()
        grammar_handler = ExLlamaV2Grammar()

        self.assign_gen_params(
            params,
            gen_settings,
            grammar_handler,
            skip_filters=True,
        )

        # Reasoning budget (ReadyArt fork): cap thought-channel tokens, then force
        # the closer tag + nudge message and let the model answer. Per-request
        # override wins over the model config. Off by default -> no behaviour change.
        _rb_tokens = unwrap(
            getattr(params, "reasoning_budget_tokens", None), self.reasoning_budget_tokens
        )
        # Per-LoRA transition guarantee: a tune that answers inside the thought channel
        # and stops there never reaches a large budget, so the forcing never fires. This
        # caps the thought at N tokens (default from the adapter entry) so the closer +
        # answer recipient ARE injected and the reply lands in the answer channel.
        # Thinking is preserved; an explicit per-request budget still wins.
        _lora_tt = int(getattr(self, "lora_force_thought_transition", 0) or 0)
        if _lora_tt > 0 and getattr(params, "reasoning_budget_tokens", None) is None:
            _rb_tokens = _lora_tt
        # The channel tags describe the model's reasoning protocol, so they are
        # published whenever reasoning is on -- not only with a budget. The
        # generator's stop-string thought gate needs them to keep roleplay stop
        # strings ("\n<Persona>:") out of the thought channel; the budget hook
        # itself is still created only when reasoning_budget_tokens > 0.
        if self.reasoning and self.reasoning_end_token:
            gen_settings.reasoning_start_tag = self.reasoning_start_token
            gen_settings.reasoning_end_tag = self.reasoning_end_token
            gen_settings.reasoning_suppress_header = self.reasoning_suppress_header
            # Muse closes the thought channel by transitioning to a new recipient
            # header (" to=<tool/user><|message|>"), not always via <|eom|>. Tell
            # the budget observer so it stops counting at the transition instead
            # of forcing the closer mid-tool-call (truncates long write_file).
            if self.is_muse:
                # FULL structural header, not the bare " to=" substring: the model
                # routinely PLANS a recipient inside its thought ("... reply to=user
                # with ..."), and a bare " to=" match treated that mention as the
                # thought closing -> the stop-string gate then fired "\n<Persona>:"
                # on the remaining THOUGHT (thought visible, reply empty). A real
                # channel transition is always the full "<|start|>assistant to=X"
                # header, which never occurs in thought prose.
                gen_settings.reasoning_channel_tag = "<|start|>assistant to="
                # The thought channel's own recipient: re-opening " to=self" is
                # still reasoning (a correction loop), NOT a transition out -- the
                # budget must keep counting/guarding instead of disarming.
                gen_settings.reasoning_self_channel = "<|start|>assistant to=self"
                # After a forced close, open the ANSWER channel explicitly. Muse
                # ends a message with <|eom|> and expects a fresh recipient header
                # next; left to itself after an abrupt close it often ends the turn
                # instead -> thought visible, reply empty. The template's final
                # answer recipient is "user" (end_turn), so this is the canonical
                # header the model would have emitted itself.
                gen_settings.reasoning_answer_tag = "<|start|>assistant to=user<|message|>"
                # Turn-end EOS ids: if the thought closes and the model emits one of
                # these BEFORE opening an answer channel, it is ending the turn with
                # an empty reply (medium-effort "thinks then <|eot|>"). The budget
                # hook's answer-guard forces the answer opener instead. Muse EOS set
                # is [<|end_of_text|> 200001, <|eot|> 200008]; <|eom|> is NOT EOS.
                gen_settings.reasoning_turn_end_ids = list(self.tokenizer.eos_token_ids)
            # Count from the first token when the prompt already opened the channel
            # (template prefill / force_thought_block), else wait for the opener.
            _tail = prompt.rstrip()
            _op = self.reasoning_start_token + (self.reasoning_suppress_header or "")
            gen_settings.reasoning_budget_start_open = (
                _tail.endswith(_op.rstrip())
                or _tail.endswith(self.reasoning_start_token)
            )
            if _rb_tokens:
                gen_settings.reasoning_budget_tokens = int(_rb_tokens)
                gen_settings.reasoning_budget_message = unwrap(
                    getattr(params, "reasoning_budget_message", None),
                    self.reasoning_budget_message,
                )

        # BUG 123: compile grammar/schema filters OFF the event loop. The kbnf
        # compiler can spin for minutes on a perfectly legal schema (measured:
        # 12 optional properties > 25 s); run synchronously here it wedged the
        # whole server (CPU 100%, GPUs 0%, no request served until restart).
        # kbnf releases the GIL, so a worker-thread build keeps the loop live;
        # the timeout bounds the request, and a timed-out build's thread is
        # abandoned (it finishes or spins harmlessly off-loop). The structural
        # guard in grammar.py rejects known-pathological schemas before this.
        if params.json_schema or params.regex_pattern or params.grammar_string:
            loop = asyncio.get_running_loop()
            try:
                await asyncio.wait_for(
                    loop.run_in_executor(
                        None, self._build_grammar_filters, params, grammar_handler,
                        prompt
                    ),
                    timeout=_GRAMMAR_BUILD_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                raise GrammarTooComplexError(
                    f"Grammar/schema compilation exceeded {_GRAMMAR_BUILD_TIMEOUT_S:.0f}s "
                    "and was abandoned to keep the server responsive. Simplify the "
                    "schema (mark fields `required`, narrow minItems/maxItems and "
                    "minLength/maxLength) or raise TABBY_GRAMMAR_BUILD_TIMEOUT."
                ) from None

        # Set banned strings
        banned_strings = params.banned_strings
        if banned_strings and len(grammar_handler.filters) > 0:
            xlogger.warning(
                "Disabling banned_strings because they cannot be used with grammar filters."
            )

            banned_strings = []

        # Regex bans (ban_regex): proactive logit-mask filters, compatible with
        # grammar filters, MP + MTP and multi-batch (no backtracking). Built off
        # the event loop like grammar filters -- the first build for a pattern
        # set compiles indexes over the vocab (a few seconds, then cached).
        ban_filters = []
        ban_regex = params.ban_regex or []
        if isinstance(ban_regex, str):
            ban_regex = [ban_regex]
        ban_regex = [p for p in ban_regex if isinstance(p, str) and p]
        if ban_regex:
            from exllamav2.generator.filters import RegexBanFilter

            def _build_ban_filters():
                return [RegexBanFilter(getattr(self, "model", None),
                                       self.tokenizer, ban_regex)]

            loop = asyncio.get_running_loop()
            try:
                ban_filters = await asyncio.wait_for(
                    loop.run_in_executor(None, _build_ban_filters), timeout=60
                )
            except Exception as e:
                xlogger.warning(
                    f"ban_regex disabled for this request: {type(e).__name__}: {e}"
                )

        # Slop word/phrase list (ban_slop): proactive Aho-Corasick logit-mask
        # filter, same protocol as ban_regex (MP + MTP + multi-batch, no
        # backtracking). Built off the event loop; per-position cost is flat in
        # the list size. Independent of ban_regex so one failing does not
        # disable the other.
        ban_slop = params.ban_slop or []
        if isinstance(ban_slop, str):
            ban_slop = [ban_slop]
        ban_slop = [p for p in ban_slop if isinstance(p, str) and p]
        if ban_slop:
            from exllamav2.generator.filters import SlopListFilter

            def _build_slop_filters():
                return [SlopListFilter(getattr(self, "model", None),
                                       self.tokenizer, ban_slop)]

            loop = asyncio.get_running_loop()
            try:
                ban_filters += await asyncio.wait_for(
                    loop.run_in_executor(None, _build_slop_filters), timeout=60
                )
            except Exception as e:
                xlogger.warning(
                    f"ban_slop disabled for this request: {type(e).__name__}: {e}"
                )

        # Set CFG scale and negative prompt
        cfg_scale = params.cfg_scale
        negative_prompt = None
        if cfg_scale not in [None, 1.0]:
            if self.fork_mode:
                xlogger.warning(
                    "CFG is not supported by the fork TP/MTP paths. Ignoring cfg_scale."
                )
            elif self.paged:
                gen_settings.cfg_scale = cfg_scale

                # If the negative prompt is empty, use the BOS token
                negative_prompt = unwrap(params.negative_prompt, self.tokenizer.bos_token)

                prompts.append(negative_prompt)
            else:
                xlogger.warning(
                    "CFG is currently disabled because paged mode is disabled. "
                    "Please use an ampere (30 series) or higher GPU for CFG support."
                )

        # Dynamically scale penalty range to output tokens
        # Only do this if freq/pres pen is enabled
        # and the repetition range is -1
        auto_scale_penalty_range = (
            gen_settings.token_frequency_penalty != 0 or gen_settings.token_presence_penalty != 0
        ) and gen_settings.token_repetition_range == -1

        stop_conditions = params.stop
        ban_eos_token = params.ban_eos_token

        # Set add_bos_token for generation
        add_bos_token = unwrap(params.add_bos_token, self.hf_model.add_bos_token())

        # Fetch EOS tokens from the HF model if they exist
        eos_tokens = self.hf_model.eos_tokens() or [self.tokenizer.eos_token_id]

        # Ban the EOS token if specified. If not, append to stop conditions
        # as well.
        # Set this below logging to avoid polluting the stop strings array
        if ban_eos_token:
            gen_settings.disallow_tokens(self.tokenizer, eos_tokens)
        else:
            stop_conditions += eos_tokens

        # Gemma-4: also stop when the model opens a new turn (<|turn>). The
        # end-of-turn token <turn|> and the <|tool_response> guard are already
        # part of the HF EOS list. Do NOT stop on <channel|>: the reasoning
        # parser must see the closing thought tag to switch back to content.
        if self.is_gemma4 and not ban_eos_token:
            turn_start = self.tokenizer.single_id("<|turn>")
            if turn_start is not None and turn_start >= 0:
                stop_conditions = list(stop_conditions) + [turn_start]

        # Get multimodal embeddings if present
        mm_embeddings_content = mm_embeddings.content if mm_embeddings else []

        # Encode both positive and negative prompts
        input_ids = [
            self.tokenizer.encode(
                prompt,
                add_bos=add_bos_token,
                encode_special_tokens=True,
                embeddings=mm_embeddings_content,
            )
            for prompt in prompts
        ]

        # The first index will always be the positive prompt
        context_len = input_ids[0].size(dim=-1)

        # The second index will be the negative prompt if CFG is enabled
        negative_context_len = input_ids[1].size(dim=-1) if negative_prompt else 0

        # Determine if the negative context or the context length is bigger
        context_to_check = max(negative_context_len, context_len)

        # BeaverNet separate context limit (unified paged pool ONLY): BeaverNet
        # lineages draw from the SAME shared pool but are capped at this depth, so
        # they allocate fewer pages and cannot crowd out the main slots' full
        # context — no extra VRAM. 0 / non-paged / non-BeaverNet = main limit.
        _bn_ctx_cap = 0
        if getattr(self.cache, "paged", False):
            from common.auth import current_source
            if current_source.get() == "beavernet":
                from common.tabby_config import config as _tabby_config
                _bn_ctx_cap = int(getattr(_tabby_config.beavernet, "max_seq_len", 0) or 0)
        _eff_max_seq = (min(self.config.max_seq_len, _bn_ctx_cap)
                        if _bn_ctx_cap > 0 else self.config.max_seq_len)

        # Automatically set max_tokens to fill up the context
        max_tokens = unwrap(params.max_tokens, 0)
        if max_tokens <= 0:
            max_tokens = _eff_max_seq - context_to_check

        # Check total length of prompt against the effective max context length
        if context_to_check > _eff_max_seq:
            preamble = "Negative prompt" if negative_context_len > context_len else "Prompt"
            _cap_src = " (BeaverNet context limit)" if _bn_ctx_cap > 0 else ""
            raise ContextLengthExceededError(
                f"{preamble} length {context_to_check} exceeds the available context size "
                f"of {_eff_max_seq} tokens{_cap_src}"
            )
        # BeaverNet: clamp generation so prompt + new tokens stays within the cap
        # (the lineage never allocates more than _eff_max_seq tokens of pool pages).
        if _bn_ctx_cap > 0 and max_tokens > _eff_max_seq - context_to_check:
            max_tokens = max(0, _eff_max_seq - context_to_check)

        # Per-key abuse limits (ReadyArt): prompt-context cap + generation-length
        # cap. Explicit max_tokens above the key's cap is rejected; auto-filled
        # lengths are clamped. Legacy owner keys are exempt.
        from common import key_limits

        key_limits.check_prompt_size(context_to_check)
        max_tokens = key_limits.apply_max_tokens_cap(max_tokens, params.max_tokens)

        # Check total required pages for CFG request to avoid overallocation
        if negative_prompt and (
            sum(
                256 * math.ceil((context + max_tokens) / 256)
                for context in (context_len, negative_context_len)
            )
            > self.cache_size
        ):
            raise ValueError(
                f"Total required page size for request "
                f"{context_len} + {negative_context_len} + {max_tokens} * 2 "
                f"is greater than cache_size {self.cache_size}"
            )

        # Log prompt to console. Add the BOS token if specified
        log_prompt(
            f"{self.tokenizer.bos_token if add_bos_token else ''}{prompt}",
            request_id,
            negative_prompt,
        )

        # Create and add a new job
        # Don't use the request ID here as there can be multiple jobs per request
        if self.fork_mode:
            job_cls = ExLlamaV2ForkJobAsync
        else:
            job_cls = ExLlamaV2DynamicJobAsync

        # LoRA identity (theplan.md §13): default COMBINE mode -- all loaded
        # adapters apply to the main model at their configured scaling, so every
        # job carries the stack's generation id. lora.per_request_routing restores
        # the legacy behavior: the OAI `model` field selects one adapter by name
        # (unknown/absent -> base, lora_id 0). MP fork only -- the row identity
        # drives the per-row masks on every rank.
        _lora_id = 0
        if self.fork_mode and getattr(self.generator.generator, "mp", False):
            from common.tabby_config import config as _tabby_config
            if getattr(_tabby_config.lora, "per_request_routing", False):
                _lname = getattr(params, "model", None)
                if _lname:
                    _lora_id = self.generator.generator.lora_id_for(_lname)
            else:
                _lora_id = self.generator.generator.combined_lora_id()

        # Muse tool calls: hold end-of-turn while an atem invoke is open so a long
        # write cannot truncate mid-content (early <|eot|> -> unclosed content ->
        # required-field 422 -> futile retry loop). Inert on non-tool Muse turns
        # (no <atem:invoke> ever opens, depth stays 0). max_new_tokens still bounds
        # runaway generation.
        job_filters = list(grammar_handler.filters) + ban_filters
        if self.is_muse and self.tool_format == "muse" and not ban_eos_token:
            from backends.exllamav2.grammar import MuseToolEotGate
            job_filters = job_filters + [
                MuseToolEotGate(self.model, self.tokenizer, eos_tokens)]

        # OAI clients send logprobs:true (bool -> int 1) plus top_logprobs:N;
        # either alone must enable reporting, and the larger count wins.
        # (Previously return_top_tokens used params.logprobs only, so
        # top_logprobs-only requests reported nothing and logprobs:true +
        # top_logprobs:5 returned only top-1.)
        _logprob_k = max(int(params.logprobs or 0), int(params.top_logprobs or 0))
        job_kwargs = dict(
            input_ids=input_ids,
            max_new_tokens=max_tokens,
            min_new_tokens=params.min_tokens,
            gen_settings=gen_settings,
            stop_conditions=stop_conditions,
            decode_special_tokens=self.default_decode_special_tokens,
            filters=job_filters,
            filter_prefer_eos=bool(grammar_handler.filters),
            return_probs=_logprob_k > 0,
            return_top_tokens=_logprob_k,
            return_logits=_logprob_k > 0,
            banned_strings=banned_strings,
            token_healing=params.token_healing,
            identifier=request_id,
            embeddings=mm_embeddings_content,
        )
        if self.fork_mode:
            job_kwargs["lora_id"] = _lora_id
            # Per-tenant prefix-cache namespace: explicit cache_salt wins, else the
            # hashed authenticated API key (per-key isolation), else "" (shared).
            from common.auth import current_source, effective_cache_salt
            job_kwargs["cache_salt"] = effective_cache_salt(getattr(params, "cache_salt", None))
            # BeaverNet-routed requests are subject to the BeaverNet-only inflight
            # cap + local-reserve admission (never the reverse). Travels on the job.
            job_kwargs["is_beavernet"] = (current_source.get() == "beavernet")
            # Best-effort auxiliary one-shot passes (/chat bookkeeping/choices/etc.)
            # are exempt from the reprocess-abuse strike/hold (bounded re-render).
            job_kwargs["aux_pass"] = bool(getattr(params, "aux_pass", False))
            # BeaverNet-routed requests get their own full-reprocess cap
            # (beavernet.max_reprocess_tokens, e.g. 64k vs the global 128k);
            # prompt length itself is not capped. The gate runs in a worker
            # thread, so the cap travels on the job, not via ContextVar.
            if current_source.get() == "beavernet":
                from common.tabby_config import config as _tabby_config
                _bn_cap = getattr(_tabby_config.beavernet, "max_reprocess_tokens", 0) or 0
                if _bn_cap > 0:
                    job_kwargs["max_reprocess_tokens"] = int(_bn_cap)
                # Separate context depth (unified pool only): carries the effective
                # limit so the generator's generation cap keeps prompt + new tokens
                # within it on continuations too. 0 = main limit (no per-job cap).
                if _bn_ctx_cap > 0:
                    job_kwargs["max_context_tokens"] = int(_eff_max_seq)
        job = job_cls(self.generator, **job_kwargs)
        await disconnect_handler.add_cleanup_task(id(job), job.cancel, ())

        # Assign the active job to the request ID
        self.active_job_ids[request_id] = job

        # Save generated tokens and full response
        # Copy over max seq len incase model is unloaded and stored jobs can complete
        # Full response is required for offset calculation
        max_seq_len = self.config.max_seq_len
        generated_tokens = 0
        full_response = ""
        metrics_result = {}

        # Get the generation status once it's ready
        try:
            async for result in job:
                # Abort if the event is set while streaming
                await disconnect_handler.poll()

                stage = result.get("stage")
                result_id = result.get("identifier")

                if stage == "streaming" and result_id == request_id:
                    chunk = unwrap(result.get("text"), "")
                    full_response += chunk

                    chunk_tokens = result.get("token_ids")
                    if chunk_tokens is not None:
                        generated_tokens += chunk_tokens.size(dim=0)

                    generation = {
                        "request_id": request_id,
                        "text": chunk,
                        "prompt_tokens": context_len,
                        "generated_tokens": generated_tokens,
                        "offset": len(full_response),
                    }

                    # Increase penalty range to generated token amount
                    if auto_scale_penalty_range:
                        gen_settings.token_repetition_range = generated_tokens

                    # Handle logprobs
                    if _logprob_k > 0:
                        self.handle_logprobs(result, generation)

                    yield generation

                    # Yield a finish chunk when generation is finished
                    if result.get("eos"):
                        log_response(request_id, full_response)
                        finish_chunk = self.handle_finish_chunk(result, request_id, full_response)
                        await disconnect_handler.finish(id(job))

                        # Save the final result for metrics logging
                        metrics_result = finish_chunk

                        yield finish_chunk
                        break
        except asyncio.CancelledError:
            if not job.cancelled:
                await job.cancel()

        except FullReprocessExceededError:
            # Client-side 400 (max_reprocess_tokens gate), NOT a generator fault.
            # Recreating here would cancel every unrelated job and wipe all slot
            # lineages + the cold store, turning other conversations' natural
            # continuations into blocked from-scratch prefills (2026-12-02 cascade).
            # The endpoint maps this to HTTP 400 full_reprocess_disabled.
            raise

        except Exception as ex:
            # Create a new generator since the current state is broken
            # No need to wait for this to finish
            import traceback as _tb
            xlogger.error(
                "FATAL ERROR with generation. "
                "Attempting to recreate the generator. "
                "If this fails, please restart the server.\n"
                + _tb.format_exc(),
                {"exception": str(ex)},
            )
            asyncio.ensure_future(self.create_generator())

            await HealthManager.add_unhealthy_event(ex)

            raise ex
        finally:
            # Log generation options to console
            # Some options are too large, so log the args instead
            log_generation_params(
                request_id=request_id,
                bos_token_id=self.tokenizer.bos_token_id,
                eos_token_id=eos_tokens,
                prompt=prompt,
                **params.model_dump(exclude={"prompt"}),
                auto_scale_penalty_range=auto_scale_penalty_range,
            )

            # Log the metrics if present
            if metrics_result:
                log_metrics(
                    request_id,
                    metrics_result,
                    context_len,
                    max_seq_len,
                )
