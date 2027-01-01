from pydantic import (
    BaseModel,
    ConfigDict,
    constr,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)
from typing import List, Literal, Optional, Union


CACHE_SIZES = Literal["FP16", "Q8", "Q6", "Q4"]
CACHE_TYPE = Union[CACHE_SIZES, constr(pattern=r"^[2-8]\s*,\s*[2-8]$")]


class Metadata(BaseModel):
    """metadata model for config options"""

    include_in_config: Optional[bool] = Field(True)


class BaseConfigModel(BaseModel):
    """Base model for config models with added metadata"""

    _metadata: Metadata = PrivateAttr(Metadata())


class ConfigOverrideConfig(BaseConfigModel):
    """Model for overriding a provided config file."""

    # TODO: convert this to a pathlib.path?
    config: Optional[str] = Field(None, description="Path to an overriding config.yml file")

    _metadata: Metadata = PrivateAttr(Metadata(include_in_config=False))


class NetworkConfig(BaseConfigModel):
    """Options for networking"""

    host: Optional[str] = Field(
        "127.0.0.1",
        description=(
            "The IP to host on (default: 127.0.0.1).\n"
            "Use 0.0.0.0 to expose on all network adapters."
        ),
    )
    port: Optional[int] = Field(5000, description="The port to host on (default: 5000).")
    disable_auth: Optional[bool] = Field(
        False,
        description=(
            "Disable HTTP token authentication with requests.\n"
            "WARNING: This will make your instance vulnerable!\n"
            "Turn on this option if you are ONLY connecting from localhost."
        ),
    )
    disable_fetch_requests: Optional[bool] = Field(
        False,
        description=(
            "Disable fetching external content in response to requests,such as images from URLs."
        ),
    )
    disable_text_completion: Optional[bool] = Field(
        False,
        description=(
            "Fully disable the text completions endpoint (default: False).\n"
            "When true, POST /v1/completions answers 404 with an explanatory error,\n"
            "and the built-in BeaverNet agent stops advertising that path (chat\n"
            "completions keep working). Kobold routes are unaffected — disable them\n"
            "via api_servers."
        ),
    )
    sse_ping_interval: Optional[int] = Field(
        15,
        ge=0,
        description=(
            "Seconds between SSE keep-alive pings on streaming responses (default: 15).\n"
            "Pings are SSE comments, ignored by compliant clients, and prevent\n"
            "connections from dropping during long prefills.\n"
            "Set to 0 to disable.\n"
            "A long prefill emits no tokens for many seconds; without keep-alive traffic\n"
            "an idle-timeout on a proxy, load balancer or client can drop the stream\n"
            "before the first token arrives. Applies to every SSE endpoint (chat,\n"
            "completions, Kobold, model load)."
        ),
    )
    send_tracebacks: Optional[bool] = Field(
        False,
        description=(
            "Send tracebacks over the API (default: False).\n"
            "NOTE: Only enable this for debug purposes."
        ),
    )
    api_servers: Optional[List[Literal["oai", "kobold"]]] = Field(
        ["OAI"],
        description=(
            'Select API servers to enable (default: ["OAI"]).\nPossible values: OAI, Kobold.'
        ),
    )

    # Converts all strings in the api_servers list to lowercase
    # NOTE: Expand if more models need this validator
    @field_validator("api_servers", mode="before")
    def api_server_validator(cls, api_servers):
        return [server_name.lower() for server_name in api_servers]


# TODO: Migrate config.yml to have the log_ prefix
# This is a breaking change.
class LoggingConfig(BaseConfigModel):
    """Options for logging"""

    log_request_summary: Optional[bool] = Field(
        True,
        description=(
            "Log one summary line per generation request (default: True).\n"
            "Shows where the request came from (BeaverNET via the built-in agent,\n"
            "or a direct client with its address), the route, model, whether it is\n"
            "tool usage and/or reasoning usage or regular chat, and streaming.\n"
            "Example: Request 3f9a2c1d: BeaverNET POST /v1/chat/completions\n"
            "model=my-model kind=chat+tools+reasoning stream=yes.\n"
            "Applies to chat completions, completions and Kobold generate."
        ),
    )
    log_file: Optional[str] = Field(
        None,
        description=(
            "Mirror ALL console output (stdout + stderr) to this file while keeping the\n"
            "terminal output. Unlike the logs/ loguru sink, this also captures spawned TP\n"
            "worker tracebacks ([rankN] worker error), print() output and native CUDA/NCCL\n"
            "crash messages, because workers inherit the tee'd descriptors. Appends, no\n"
            "rotation (default: None = off). Example: logs/server.log"
        ),
    )
    log_http_access: Optional[bool] = Field(
        False,
        description=(
            "Log uvicorn's per-request HTTP access lines (default: False).\n"
            'Example: 10.0.0.50:0 - "POST /v1/embeddings HTTP/1.1" 200.\n'
            "Off by default to keep the console quiet under high request rates;\n"
            "generation requests are still summarized by log_request_summary and\n"
            "embedding usage by log_embedding_summary_interval."
        ),
    )
    log_embedding_summary_interval: Optional[int] = Field(
        60,
        description=(
            "Seconds between aggregated embedding usage summary lines (default: 60,\n"
            "0 = off). One INFO line per window attributes usage to the API-key user\n"
            "identifiers instead of logging every embedding request. Example:\n"
            "Embeddings (60s): user=alice 42 reqs, 128 inputs, 18432 tok.\n"
            "Per-request embedding lines are always available at TABBY_LOG_LEVEL=DEBUG."
        ),
    )


class ModelConfig(BaseConfigModel):
    """
    Options for model overrides and loading
    Please read the comments to understand how arguments are handled
    between initial and API loads
    """

    # TODO: convert this to a pathlib.path?
    model_dir: str = Field(
        "models",
        description=(
            "Directory to look for models (default: models).\n"
            "Windows users, do NOT put this path in quotes!"
        ),
    )
    inline_model_loading: Optional[bool] = Field(
        False,
        description=(
            "Allow direct loading of models "
            "from a completion or chat completion request (default: False).\n"
            "This method of loading is strict by default.\n"
            "Enable dummy models to add exceptions for invalid model names."
        ),
    )
    use_dummy_models: Optional[bool] = Field(
        False,
        description=(
            "Sends dummy model names when the models endpoint is queried. "
            "(default: False)\n"
            "Enable this if the client is looking for specific OAI models.\n"
        ),
    )
    dummy_model_names: List[str] = Field(
        default=["gpt-3.5-turbo"],
        description=(
            "A list of fake model names that are sent via the /v1/models endpoint. "
            '(default: ["gpt-3.5-turbo"])\n'
            "Also used as bypasses for strict mode if inline_model_loading is true."
        ),
    )
    model_name: Optional[str] = Field(
        None,
        description=(
            "An initial model to load.\n"
            "Make sure the model is located in the model directory!\n"
            "REQUIRED: This must be filled out to load a model on startup."
        ),
    )
    model_alias: Optional[str] = Field(
        None,
        description=(
            "An alternate public name for the loaded model. When set, the model "
            "card reported by /v1/models and /v1/model uses this alias instead of "
            "the model directory name, so clients can address the model by a "
            "custom name. The underlying directory/load is unchanged."
        ),
    )
    use_as_default: List[str] = Field(
        default_factory=list,
        description=(
            "Names of args to use as a fallback for API load requests (default: []).\n"
            "For example, if you always want cache_mode to be Q4 "
            'instead of on the inital model load, add "cache_mode" to this array.\n'
            "Example: ['max_seq_len', 'cache_mode']."
        ),
    )
    backend: Optional[str] = Field(
        None,
        description=(
            "Backend to use for this model (auto-detect if not specified)\n"
            "Options: exllamav2, exllamav3"
        ),
    )
    max_seq_len: Optional[int] = Field(
        None,
        description=(
            "Max sequence length (default: 4096).\nSet to -1 to fetch from the model's config.json"
        ),
        ge=-1,
    )
    cache_size: Optional[int] = Field(
        None,
        description=(
            "Size of the prompt cache to allocate (default: max_seq_len).\n"
            "Must be a multiple of 256 and can't be less than max_seq_len.\n"
            "For CFG, set this to 2 * max_seq_len."
        ),
        multiple_of=256,
        gt=0,
    )
    cache_mode: Optional[CACHE_TYPE] = Field(
        "FP16",
        description=(
            "Enable different cache modes for VRAM savings (default: FP16).\n"
            f"Possible values for exllamav2: {str(CACHE_SIZES)[15:-1]}.\n"
            "For exllamav3, specify the pair k_bits,v_bits where k_bits and v_bits "
            "are integers from 2-8 (i.e. 8,8)."
        ),
    )
    tensor_parallel: Optional[bool] = Field(
        False,
        description=(
            "Load model with tensor parallelism (default: False).\n"
            "Falls back to autosplit if GPU split isn't provided.\n"
            "This ignores the gpu_split_auto value."
        ),
    )
    tensor_parallel_backend: Optional[str] = Field(
        "native",
        description=(
            "Sets a backend type for tensor parallelism. (default: native).\n"
            "Options: native, nccl\n"
            "Native is recommended for PCIe GPUs\n"
            "NCCL is recommended for NVLink.\n"
            "ExllamaV2 (ReadyArt fork) additionally supports: sp, mp\n"
            "sp: single-process TP with the streaming generator (required for\n"
            "sliding-window models like Gemma-4) and optional MTP drafting.\n"
            "mp (alias: nccl): one worker process per GPU, optional MTP drafting."
        ),
    )
    tp_graphs: Optional[bool] = Field(
        True,
        description=(
            "Capture TP decode steps into CUDA graphs (default: True).\n"
            "ExllamaV2 ReadyArt fork only (sp/mp backends).\n"
            "Sets EXL2_TP_GRAPHS. Disable to fall back to eager TP decode."
        ),
    )
    flashinfer_plan_cache: Optional[bool] = Field(
        False,
        description=(
            "Cache FlashInfer attention plans keyed on shape (default: False).\n"
            "ExllamaV2 ReadyArt fork only. Sets EXLLAMA_FLASHINFER_PLAN_CACHE.\n"
            "Experimental: re-planning on every call is the correctness-first default."
        ),
    )
    gpu_split_auto: Optional[bool] = Field(
        True,
        description=(
            "Automatically allocate resources to GPUs (default: True).\n"
            "Not parsed for single GPU users."
        ),
    )
    autosplit_reserve: List[float] = Field(
        [96],
        description=(
            "Reserve VRAM used for autosplit loading (default: 96 MB on GPU 0).\n"
            "Represented as an array of MB per GPU."
        ),
    )
    gpu_split: List[float] = Field(
        default_factory=list,
        description=(
            "Array of VRAM sizes to split between GPUs, in GB (default: []).\n"
            "Used with tensor parallelism."
        ),
    )
    rope_scale: Optional[float] = Field(
        1.0,
        description=(
            "Rope scale (default: 1.0).\n"
            "Same as compress_pos_emb.\n"
            "Use if the model was trained on long context with rope.\n"
            "Leave blank to pull the value from the model."
        ),
    )
    rope_alpha: Optional[Union[float, Literal["auto"]]] = Field(
        None,
        description=(
            "Rope alpha (default: None).\n"
            'Same as alpha_value. Set to "auto" to auto-calculate.\n'
            "Leaving this value blank will either pull from the model "
            "or auto-calculate."
        ),
    )
    chunk_size: Optional[int] = Field(
        2048,
        description=(
            "Chunk size for prompt ingestion (default: 2048).\n"
            "A lower value reduces VRAM usage but decreases ingestion speed.\n"
            "NOTE: Effects vary depending on the model.\n"
            "An ideal value is between 512 and 4096."
        ),
        gt=0,
    )
    swa_prefill_tile: Optional[int] = Field(
        2048,
        description=(
            "Sliding-window (SWA) prefill tile, in tokens (default: 2048; 0 = legacy).\n"
            "Bounds the SWA ring depth to sliding_window + this tile, DECOUPLED from "
            "chunk_size. Prompt ingestion then tiles at this size for SWA models, so "
            "raising chunk_size no longer grows every sliding layer's KV ring.\n"
            "Matters on SWA-heavy models (Gemma-4: 50 of 60 layers sliding, one ring per "
            "batch slot plus per retained idle lineage): chunk_size 2048->4096 otherwise "
            "adds ~2 GiB of ring KV per rank. 0 restores ring = window + chunk_size.\n"
            "No effect on models without a sliding window."
        ),
        ge=0,
    )
    output_chunking: Optional[bool] = Field(
        True,
        description=(
            "Use output chunking (default: True)\n"
            "Instead of allocating cache space for the entire completion at once, "
            "allocate in chunks as needed.\n"
            "Used by EXL3 models only.\n"
        ),
    )
    max_batch_size: Optional[int] = Field(
        None,
        description=(
            "Set the maximum number of generation jobs that can run concurrently\n"
            "The default maximum batch size for transformer architectures is 32. Recurrent\n"
            "models with linear or sliding attention use more VRAM to support larger batches,\n"
            "so the default value is reduced to 4. If you do not require concurrency at all, you\n"
            "can reduce it further to minimize VRAM overhead."
        ),
        ge=1,
    )
    prompt_cache_offload: Optional[bool] = Field(
        False,
        description=(
            "Offload idle prompt-cache lineages to host RAM (default: False).\n"
            "ExllamaV2 ReadyArt fork only: mp tensor-parallel backend + MTP drafting\n"
            "(single-sequence and multi-batch). The VRAM cache rows keep the hot\n"
            "lineages; when a new job needs a row, the oldest/least-used idle lineage\n"
            "is copied to RAM instead of being discarded, and a later request matching\n"
            "it restores the K/V (plus the MTP draft shadow) in milliseconds instead of\n"
            "re-prefilling the whole context. RAM usage is capped by\n"
            "prompt_cache_ram_limit_mb; the coldest entries are evicted first when the\n"
            "cap is reached. DFlash drafting is not supported (the option is ignored).\n"
            "Built-in Qwen3.5/Qwen3.8 MTP is supported (the drafter's own KV travels\n"
            "with the lineage). Hybrid GDN lineages restore only at their full\n"
            "committed position (recurrent state cannot be truncated); divergent\n"
            "prompts re-prefill. EXPERIMENTAL."
        ),
    )
    prompt_cache_ram_limit_mb: Optional[int] = Field(
        8192,
        description=(
            "Host RAM cap for offloaded prompt-cache lineages, in MB (default: 8192).\n"
            "Only used when prompt_cache_offload is enabled. When the store is full,\n"
            "the oldest/least-used lineages are evicted first -- to the DISK tier when\n"
            "prompt_cache_disk_path is set, otherwise dropped (a later request\n"
            "re-prefills them). The cap is enforced before every offload; the cache\n"
            "system never allocates VRAM and never exceeds this budget. EXPERIMENTAL."
        ),
        ge=256,
    )
    prompt_cache_disk_path: Optional[str] = Field(
        None,
        description=(
            "Directory for the DISK tier of the prompt cache (default: None = off).\n"
            "ExllamaV2 ReadyArt fork only, mp backend + MTP drafting. User-configured\n"
            "path on NVMe/SSD. Works as VRAM+DISK (prompt_cache_offload false) or\n"
            "VRAM+RAM+DISK (both enabled): RAM-cap evictions tier to disk instead of\n"
            "being dropped, and disk-cap evictions delete the oldest/least-used\n"
            "lineages. Each rank writes/reads its OWN shard files in parallel (KV\n"
            "never crosses the process pipes); prompts are identified from a tiny\n"
            "in-RAM index (token ids + metadata) without reading the multi-GB\n"
            "payloads. Hard byte cap: prompt_cache_disk_limit_mb. The disk cache\n"
            "PERSISTS across restarts by default (prompt_cache_disk_persist): flushed\n"
            "at shutdown, restored at startup, invalidated only on model/setting\n"
            "change. Env overrides:\n"
            "EXL2_PROMPT_DISK_PATH / EXL2_PROMPT_DISK_LIMIT_MB; EXL2_PROMPT_DISK=0\n"
            "disables the disk tier. EXPERIMENTAL."
        ),
    )
    prompt_cache_disk_limit_mb: Optional[int] = Field(
        102400,
        description=(
            "Hard DISK cap for the prompt-cache disk tier, in MB (default: 102400\n"
            "= 100 GB). Only used when prompt_cache_disk_path is set. When the store\n"
            "is near full, the oldest/least-used lineages' files are deleted to make\n"
            "room (same LRU semantics as the RAM tier); the disk never overfills\n"
            "past this budget. EXPERIMENTAL."
        ),
        ge=256,
    )
    prompt_cache_disk_persist: Optional[bool] = Field(
        None,
        description=(
            "Persist the DISK prompt-cache tier across server restarts (default:\n"
            "true when unset). At shutdown the ENTIRE live prompt cache (VRAM rows +\n"
            "RAM tier) is flushed to disk within the cap (coldest dropped when full);\n"
            "at startup the disk index is restored instead of wiped. Lineages are\n"
            "invalidated ONLY by a model change or a setting change that alters the\n"
            "K/V meaning (precisions, geometry, rope, chunk size, TP layout, drafter).\n"
            "False restores the old ephemeral behavior (wipe at init). Env override:\n"
            "EXL2_PROMPT_DISK_PERSIST (explicit config wins over launch env)."
        ),
    )
    prompt_cache_v2_metadata_path: Optional[str] = Field(
        None,
        description=(
            "Directory for the V2 prompt-cache store's LOOKUP METADATA on a fast\n"
            "SSD/NVMe path (default: None = off). ExllamaV2 ReadyArt fork only, mp\n"
            "backend + MTP drafting. Second, optional prompt-cache system: when\n"
            "enabled (together with prompt_cache_v2_data_path) it DISABLES the first\n"
            "system (prompt_cache_offload RAM tier + prompt_cache_disk_path disk\n"
            "tier). NO prompt cache is kept in RAM: the token-id/lookup index lives\n"
            "here (small high-IOPS reads), while the multi-GB K/V payloads live on\n"
            "prompt_cache_v2_data_path (a high-bandwidth, low-IOPS volume such as a\n"
            "RAID0 HDD array). Persists across restarts AND reboots (fsynced writes,\n"
            "atomic index replace); invalidated only on model/setting change.\n"
            "Env overrides: EXL2_PROMPT_V2_META_PATH / EXL2_PROMPT_V2_DATA_PATH /\n"
            "EXL2_PROMPT_V2_LIMIT_MB; kill switch EXL2_PROMPT_V2=0. EXPERIMENTAL."
        ),
    )
    prompt_cache_v2_data_path: Optional[str] = Field(
        None,
        description=(
            "Directory for the V2 prompt-cache store's K/V PAYLOADS on a separate\n"
            "high-bandwidth, low-IOPS volume (e.g. a RAID0 HDD array). One large\n"
            "shard file per rank per lineage, written/read sequentially with all\n"
            "ranks in parallel -- no small random I/O on the array. Hard byte cap:\n"
            "prompt_cache_v2_limit_mb (LRU eviction). Required together with\n"
            "prompt_cache_v2_metadata_path to enable the V2 store. EXPERIMENTAL."
        ),
    )
    prompt_cache_v2_limit_mb: Optional[int] = Field(
        512000,
        description=(
            "Hard cap for the V2 prompt-cache data volume, in MB (default: 512000\n"
            "= 500 GB). The oldest/least-used lineages are deleted first when full\n"
            "(same LRU semantics as the first system's disk tier). Only used when\n"
            "the V2 store is enabled. EXPERIMENTAL."
        ),
        ge=256,
    )
    warmup: Optional[bool] = Field(
        False,
        description=(
            "Run a startup warmup after the model loads (default: False).\n"
            "ExllamaV2 ReadyArt fork only. Sends short dummy generations through the\n"
            "real serving path -- one chat-formatted and one raw-completion request --\n"
            "so the target/drafter CUDA graphs capture and kernels JIT before the\n"
            "first real request (the first response otherwise pays the one-time\n"
            "graph-capture cost). Uses the MTP speculative path when drafting is\n"
            "enabled. Output is discarded; a warmup failure is logged and never\n"
            "blocks the load. Adds a few seconds to model load time."
        ),
    )
    warmup_tokens: Optional[int] = Field(
        32,
        description=(
            "Number of tokens each warmup request generates (default: 32).\n"
            "Only used when warmup is enabled. Enough to capture the decode/verify\n"
            "graphs; larger values warm more steps but take longer."
        ),
        ge=1,
        le=512,
    )
    prompt_template: Optional[str] = Field(
        None,
        description=(
            "Set the prompt template for this model. (default: None)\n"
            "If empty, attempts to look for the model's chat template.\n"
            "If a model contains multiple templates in its tokenizer_config.json,\n"
            "set prompt_template to the name of the template you want to use.\n"
            "NOTE: Only works with chat completion message lists!"
        ),
    )
    vision: Optional[bool] = Field(
        False,
        description=("Enables vision support if the model supports it. (default: False)"),
    )
    force_enable_thinking: bool = Field(
        False,
        description=(
            "Force-enable reasoning in template args\n"
            "Injects the enable_thinking: True into the model's template arguments. This doesn't\n"
            "force reasoning or affect how reasoning content is parsed, but some clients will\n"
            "not explicitly enable this and some models need it to properly enter reasoning mode."
        ),
    )
    force_thought_block: bool = Field(
        False,
        description=(
            "Prefill the reasoning opener so the model must think (default: False).\n"
            "Appends the reasoning start token (+ suppress_header, e.g. Gemma-4's\n"
            "'<|channel>thought\\n') to the prompt when reasoning is enabled and the template\n"
            "did not already open the channel. Many finetunes do not spontaneously emit the\n"
            "thought opener; prefilling it forces them into the reasoning channel. Requires\n"
            'reasoning: true. Skipped when thinking is disabled or the opener is already present.'
        ),
    )
    reasoning_budget_tokens: int = Field(
        0,
        ge=0,
        description=(
            "Cap the tokens the model may spend inside its reasoning/thought channel\n"
            "(default: 0 = unlimited). ExllamaV2 ReadyArt fork only.\n"
            "Once the budget is spent, reasoning_budget_message + the reasoning\n"
            "closer tag + the answer-channel opener are FORCED into the stream\n"
            "token-by-token and normal sampling resumes on the final answer -- so the\n"
            "model still answers, it just stops thinking. The message lands INSIDE the\n"
            "thought block (before the closer), so it is visible in reasoning_content.\n"
            "The forced text becomes part of the sequence, so there is no re-prefill\n"
            "and no second request.\n"
            "Counting starts when the thought channel opens (or immediately when the\n"
            "prompt already opened it, e.g. force_thought_block / a template prefill).\n"
            "If the model closes the channel on its own before the cap, nothing is\n"
            "forced. Requires reasoning: true and a reasoning_end_token.\n"
            "MTP cost is confined to the forcing window: while counting, the budget\n"
            "never alters a token, so probabilistic speculative acceptance stays ON\n"
            "at full speed. Only the injected closer/message tokens trigger a resync.\n"
            "Skipped on built-in MTP (Qwen3.5/3.8), which is greedy-only.\n"
            "Per-request override: reasoning_budget_tokens."
        ),
    )
    reasoning_budget_message: str = Field(
        "",
        description=(
            "Text injected at the END of the thought block, immediately BEFORE the\n"
            "reasoning closer, when reasoning_budget_tokens is exhausted (default:\n"
            "empty = just close the channel). ExllamaV2 ReadyArt fork only.\n"
            "It streams as reasoning_content, so the reader sees why thinking stopped.\n"
            "The loop guard uses its own notice (it reports repeating reasoning,\n"
            "not an exhausted budget).\n"
            "Use it to steer the model straight to its answer, e.g.\n"
            "'\\n\\nI have reached my reasoning limit. Final answer:'\n"
            "It is forced verbatim as tokens, then sampling resumes.\n"
            "Per-request override: reasoning_budget_message."
        ),
    )
    reasoning: bool = Field(
        False,
        description=(
            "Enable the reasoning parser (default: False).\n"
            "Split response message into reasoning_content and content fields."
        ),
    )
    reasoning_start_token: str = Field(
        "<think>",
        description="Start token for the reasoning parser (default: <think>).",
    )
    reasoning_end_token: str = Field(
        "</think>",
        description="End token for the reasoning parser (default: </think>).",
    )
    reasoning_suppress_header: str = Field(
        None,
        description=(
            "Suppress this text whenever it appears in the beginning of a reasoning block "
            "(default: None)."
        ),
    )
    tool_format: Optional[str] = Field(
        None,
        description=(
            "Tool format, e.g. 'qwen3_coder'. See docs for supported formats. If left blank, \n"
            "tool calls from the model will not be parsed by the server."
        ),
    )

    kv_cache_int8: Optional[bool] = Field(
        False,
        description=(
            "INT8 PRIMARY KV cache (default: False = fp16).\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_KV_INT8. Ampere has no FP8, so\n"
            "K/V are symmetric per-(token,head) INT8 with fp16 scales, read by a\n"
            "custom multi-warp split-KV attention kernel (decode AND MTP verify).\n"
            "INT8 is the ONLY full-depth KV storage on the full-attention layers —\n"
            "no fp16 shadow alongside — halving KV VRAM (~-50% vs fp16). fp16\n"
            "full-depth buffers exist only as transient prefill staging (freed when\n"
            "prefill ends); SWA rings stay fp16. With MTP, the drafter's joined KV\n"
            "shadow goes INT8 too (half the gather pipe bytes). MP backend, full\n"
            "layers with head_dim 256/512; models with logit softcapping stay fp16."
        ),
    )
    kv_cache: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "KV cache precision for the FULL-ATTENTION layers, both K and V\n"
            "(default: fp16, or int8 when kv_cache_int8 is true).\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_KV. Overrides kv_cache_int8.\n"
            "fp16: no quantization. int8/q8: symmetric per-(token,head) INT8,\n"
            "~50% KV VRAM. q6: symmetric 6-bit (4 values / 3 bytes), ~62% KV\n"
            "VRAM — between int8 and fp16 in accuracy. int4/q4: symmetric 4-bit\n"
            "(packed nibbles), ~75% KV VRAM — coarsest, A/B against q6/int8.\n"
            "q6/int4 use per-group(32) scales (EXL2_KV_Q_GROUP). The quantized\n"
            "copy is PRIMARY: no fp16 shadow is kept alongside, and fp16\n"
            "full-depth buffers exist only as transient prefill staging.\n"
            "K and V can be set independently with kv_cache_k / kv_cache_v.\n"
            "Sliding-window layers are controlled separately by swa_kv_cache.\n"
            "MP/TP backend; models with logit softcapping stay fp16."
        ),
    )
    kv_cache_k: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "K-cache precision for the FULL-ATTENTION layers, independent of V\n"
            "(default: follows kv_cache / kv_cache_int8). Sets EXL2_KV_K.\n"
            "ExllamaV2 ReadyArt fork only. Example: kv_cache_k fp16 +\n"
            "kv_cache_v int8 keeps K exact while halving V. K carries most of\n"
            "the attention-logit error, so fp16 K + quantized V is usually the\n"
            "better quality/VRAM trade than the reverse. A fp16 side stays\n"
            "persistent full-depth storage (no staging); only the quantized\n"
            "side is packed."
        ),
    )
    kv_cache_v: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "V-cache precision for the FULL-ATTENTION layers, independent of K\n"
            "(default: follows kv_cache / kv_cache_int8). Sets EXL2_KV_V.\n"
            "ExllamaV2 ReadyArt fork only. Same options as kv_cache_k."
        ),
    )
    swa_kv_cache: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "KV cache precision for the SLIDING-WINDOW (SWA) layers, both K and V,\n"
            "SEPARATE from the full-attention layers (default: fp16).\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_KV_SWA.\n"
            "SWA layers only ever attend to the last sliding_window tokens, so\n"
            "their ring buffers are small — but on a hybrid model (e.g. Gemma-4,\n"
            "50 of 60 layers sliding) they are the majority of the layers, and\n"
            "quantizing them is often the bigger VRAM win. Quantization error\n"
            "here is bounded by the window (it cannot accumulate over the whole\n"
            "context), which makes SWA layers more tolerant of coarse precision\n"
            "than full-attention layers. Same options as kv_cache; K and V can\n"
            "be set independently with swa_kv_cache_k / swa_kv_cache_v."
        ),
    )
    swa_kv_cache_k: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "K-cache precision for the SLIDING-WINDOW layers, independent of V\n"
            "(default: follows swa_kv_cache). Sets EXL2_KV_SWA_K.\n"
            "ExllamaV2 ReadyArt fork only. Same options as kv_cache_k."
        ),
    )
    swa_kv_cache_v: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "V-cache precision for the SLIDING-WINDOW layers, independent of K\n"
            "(default: follows swa_kv_cache). Sets EXL2_KV_SWA_V.\n"
            "ExllamaV2 ReadyArt fork only. Same options as kv_cache_k."
        ),
    )
    unified_kv_cache: Optional[bool] = Field(
        None,
        description=(
            "Unified paged KV cache pool (vLLM-style): one shared physical page\n"
            "arena per layer instead of static per-slot full-depth rows; slots\n"
            "take only the pages they need and freed capacity holds salt-tagged\n"
            "lineages. Strict per-tenant isolation (cache_salt + LoRA identity on\n"
            "every page; no cross-tenant reads or dedup). Sets EXL2_KV_POOL.\n"
            "ExllamaV2 ReadyArt fork only, MP tensor-parallel. EXPERIMENTAL.\n"
            "Supports hybrid backbones (NemoChonk, Qwen3.8-Flash-Next/Qwen4-Exp):\n"
            "the full-attention DSA/QSA per-token KV is pooled while the GDN/GDP\n"
            "recurrent state + indexer keys + PLE conv stay per-slot; FP16 KV only,\n"
            "eager (TP graphs disabled for a hybrid on the pool). SWA hybrids not\n"
            "yet pooled. Default: off (legacy row-per-slot cache). Absent = do not\n"
            "override a launch-time EXL2_KV_POOL env flag."
        ),
    )
    head_int8: Optional[bool] = Field(
        False,
        description=(
            "DEPRECATED alias for head_weights: true = int8, false = fp16.\n"
            "Kept for existing configs; head_weights takes precedence when set.\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_HEAD_INT8. Requires an fp16\n"
            "(HB16) head checkpoint: at load, the head is quantized to symmetric\n"
            "per-group(128) INT8 with fp16 scales (same scheme as the drafter INT8\n"
            "weights) and the fp16 copy is DROPPED — INT8 is primary, halving head\n"
            "VRAM (~-336 MB/rank on a 4-way vocab-parallel Gemma-4-31B head) and\n"
            "halving the logits GEMV weight traffic (decode, MTP verify and\n"
            "prefill last-token logits all run the INT8 kernel; graph-safe).\n"
            "Quantized HB8/HB6 heads are unaffected (still unsupported on MP).\n"
            "LoRA replacement heads stay fp16. Logits are slightly perturbed vs\n"
            "fp16; greedy argmax is preserved in practice."
        ),
    )
    head_weights: Optional[Literal["f16", "fp16", "int8", "int4", "q6"]] = Field(
        None,
        description=(
            "lm_head weight precision (default: fp16). Overrides head_int8.\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_HEAD_WEIGHTS. Requires an\n"
            "fp16 (HB16) head checkpoint. int8: per-group(128) symmetric INT8,\n"
            "~50% head VRAM, ~2x logits GEMV. int4: per-group(32) symmetric INT4\n"
            "(packed nibbles), ~72% head VRAM, ~4x logits GEMV — coarser logits,\n"
            "so MTP/EAGLE acceptance can drop more than INT8; A/B against int8.\n"
            "q6: per-group(32) symmetric 6-bit (4 weights / 3 bytes), ~62% head\n"
            "VRAM — between int8 and int4 in accuracy and size.\n"
            "The quantized copy is PRIMARY (fp16 dropped); decode, MTP verify and\n"
            "prefill last-token logits all run the weight-only kernel (graph-safe).\n"
            "Quantized HB8/HB6 heads are unaffected (still unsupported on MP).\n"
            "LoRA replacement heads stay fp16."
        ),
    )
    requant_weights: Optional[Literal["off", "int4", "q6", "int8", "fp16"]] = Field(
        "off",
        description=(
            "Per-layer on-demand weight requantization for EXL2.5 target layers\n"
            "(default: off). ExllamaV2 ReadyArt fork only. Sets EXL2_REQUANT_WEIGHTS.\n"
            "Applied at LOAD to every eligible linear: dequantize the layer and\n"
            "re-quantize weight-only to the target (int4/q6/int8; fp16 keeps dense).\n"
            "HARD never-upcast guard: a layer may only keep or LOWER precision — an\n"
            "8-bpw layer can go int8/q6/int4 but a 4-bpw layer can ONLY go int4;\n"
            "fp16 is legal only for an already-fp16 source. Lower-bpw layers are\n"
            "skipped + counted in the load log. The guard compares NOMINAL bits\n"
            "(scale overhead ignored: int8 grp128 ~8.06 bpw, q6 ~6.5 bpw).\n"
            "lm_head is excluded (use head_weights). Row-parallel shards\n"
            "(o_proj/down_proj) and in-process-TP list shards stay EXL2.5 in v1.\n"
            "Use requant_map for per-layer targets and the admin hot-swap endpoint\n"
            "for runtime changes."
        ),
    )
    requant_map: Optional[dict] = Field(
        None,
        description=(
            "Per-layer requant targets (complex option). Mapping of module-key\n"
            "fnmatch pattern (e.g. '*.layers.10.*', 'model.layers.5.mlp.gate_proj')\n"
            "or decimal layer index -> target (int4/q6/int8/fp16). Overrides\n"
            "requant_weights for matched layers. Sets EXL2_REQUANT_MAP (JSON).\n"
            "Illegal upcast attempts on an explicitly-mapped layer are REJECTED\n"
            "with a clear error (never-upcast guard). ExllamaV2 ReadyArt fork only."
        ),
    )
    moe_offload_experts: Optional[Union[int, Literal["all", "none"]]] = Field(
        0,
        description=(
            "MoE expert CPU/RAM offload BY EXPERT COUNT (default: 0 = off).\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_MOE_OFFLOAD. The last N experts\n"
            "of every MoE layer live in pinned host RAM; one shared GPU staging slot\n"
            "per layer is H2D-filled on demand when routing selects them. 'all'\n"
            "offloads every expert, 'none'/0 disables; N >= the model's expert count\n"
            "also offloads ALL. Applies to Qwen3/Qwen4-Exp MoE, Gemma-4 MoE and\n"
            "NemoChonk (under TP each rank offloads its own expert shard). Forces the\n"
            "per-expert torch loop (the fused MoE kernel needs every expert resident)\n"
            "— slower decode, much lower VRAM; TP graph capture is disabled."
        ),
    )
    priority_queue: Optional[bool] = Field(
        False,
        description=(
            "Shortest-prompt-first admission for MP+MTP multi-batch (default: False).\n"
            "ExllamaV2 ReadyArt fork only, requires max_batch_size > 1. Large prefills\n"
            "stall concurrent generation, so short prompts are admitted first and long\n"
            "prompts last. A small batching window (batch_window_ms) collects arriving\n"
            "short prompts so they can be admitted together into the batch slots.\n"
            "priority_max_wait_ms ages long prompts forward to bound starvation.\n"
            "Also enables the reprocess-abuse penalty (reprocess_* options)."
        ),
    )
    batch_window_ms: Optional[int] = Field(
        50,
        description=(
            "Micro-batch admission window in milliseconds (default: 50).\n"
            "When priority_queue is on, an idle batch waits up to this long for more\n"
            "arrivals before admitting, so short prompts arriving alongside a long\n"
            "prompt go first and batch together. Keep small to avoid frustrating API\n"
            "latency. 0 disables the window (pure shortest-first ordering)."
        ),
    )
    batch_window_max_tokens: Optional[int] = Field(
        4096,
        description=(
            "Prompt-length threshold for the batching window (default: 4096 tokens).\n"
            "Prompts at or below this length are 'short' for scheduling purposes."
        ),
    )
    priority_max_wait_ms: Optional[int] = Field(
        30000,
        description=(
            "Starvation guard for priority_queue (default: 30000 ms).\n"
            "A pending prompt that has waited longer than this is promoted ahead of\n"
            "shorter prompts, so a continuous stream of short requests cannot block\n"
            "a long prompt indefinitely."
        ),
    )
    reprocess_min_tokens: Optional[int] = Field(
        8192,
        description=(
            "Reprocess-abuse penalty threshold (default: 8192 tokens).\n"
            "With priority_queue on, prompts at least this long that FULLY re-prefill\n"
            "from scratch (cache miss — not a continuation or re-rendered last reply)\n"
            "are tracked by prompt fingerprint. Repeated full reprocesses of the same\n"
            "long document are deprioritized behind well-behaved traffic."
        ),
    )
    reprocess_strikes: Optional[int] = Field(
        2,
        description=(
            "Full-reprocess strikes before deprioritization (default: 2).\n"
            "The first full prefill of a long document is normal; from this many full\n"
            "reprocesses within reprocess_window_s, repeats of that fingerprint rank\n"
            "last and are held briefly before admission."
        ),
    )
    reprocess_window_s: Optional[int] = Field(
        300,
        description=(
            "Strike counting window in seconds (default: 300).\n"
            "Full-reprocess strikes older than this expire."
        ),
    )
    reprocess_hold_ms: Optional[int] = Field(
        5000,
        description=(
            "Admission hold for flagged reprocess abusers (default: 5000 ms).\n"
            "Flagged prompts wait this long before admission so well-behaved arrivals\n"
            "can jump ahead. reprocess_max_wait_ms overrides the hold."
        ),
    )
    reprocess_max_wait_ms: Optional[int] = Field(
        120000,
        description=(
            "Starvation guard for flagged abusers (default: 120000 ms).\n"
            "Longer than priority_max_wait_ms — delays for abusers are intentional,\n"
            "but they still eventually run."
        ),
    )
    max_reprocess_tokens: Optional[int] = Field(
        0,
        description=(
            "Hard cap on FULL from-scratch prompt prefills (default: 0 = off).\n"
            "ExllamaV2 ReadyArt fork only, MP+MTP prompt-cache paths (scalar and\n"
            "multi-batch). When > 0, ANY request whose prompt is longer than this\n"
            "many tokens and would prefill from scratch — a brand-new prompt or a\n"
            "full re-process of cached context — is rejected with HTTP 400\n"
            "(code full_reprocess_disabled). Partial re-processing is never\n"
            "gated: conversations may grow naturally past the cap through\n"
            "continuations, boundary restores, shared-prefix rewinds and clones,\n"
            "so edits to recent history keep working. Env override:\n"
            "EXL2_MAX_REPROCESS_TOKENS."
        ),
    )
    ngram_mode: Optional[str] = Field(
        "disk",
        description=(
            "Engram (hashed n-gram embedding) table storage (default: disk).\n"
            "ExllamaV2 ReadyArt fork only, for models with engram tables (e.g.\n"
            "Qwen3.8-Flash-Next). 'disk': pread rows from the safetensors file on\n"
            "SSD/NVMe per lookup (no host RAM cost). 'ram': full table resident in\n"
            "host RAM (fastest, can be tens of GB). 'hybrid': disk + a bounded LRU\n"
            "row cache in host RAM (ngram_hybrid_mb) — hot n-grams serve from RAM,\n"
            "cold rows pread. Sets EXL2_NGRAM_MODE. Never resident in VRAM."
        ),
    )
    ngram_hybrid_mb: Optional[int] = Field(
        1024,
        description=(
            "Host-RAM budget for the hybrid ngram row cache in MB (default: 1024).\n"
            "Only used when ngram_mode is 'hybrid'. Sets EXL2_NGRAM_HYBRID_MB."
        ),
    )
    priority_preempt: Optional[bool] = Field(
        False,
        description=(
            "Mid-prefill preemption (default: False, opt-in).\n"
            "With priority_queue on, admit newly arrived single-chunk short jobs\n"
            "between chunks of a long prefill so they decode while it continues.\n"
            "The earlier slot-reuse crash chain (negative gather delta, pending-list\n"
            "races, batch MTP 'recommit: invalid position') is fixed: a slot is free\n"
            "only when it holds no job, so a nested admission can never reset the\n"
            "prefilling row. Verified under contention (batch 4, 21k prefill + 5\n"
            "shorts mid-prefill). Without it, short prompts still go ahead of\n"
            "PENDING long prompts and the reprocess penalty applies."
        ),
    )
    prompt_preempt: Optional[bool] = Field(
        None,
        description=(
            "Alias for priority_preempt (mid-prefill preemption). When set,\n"
            "takes precedence over priority_preempt; when unset, priority_preempt\n"
            "applies. Same behavior and requirements (priority_queue on,\n"
            "max_batch_size > 1)."
        ),
    )

    _metadata: Metadata = PrivateAttr(Metadata())
    model_config = ConfigDict(protected_namespaces=())


class DraftModelConfig(BaseConfigModel):
    """
    Options for draft models (speculative decoding)
    This will use more VRAM!
    """

    draft_mode: Optional[Literal["model", "disabled", "mtp", "dflash", "eagle", "ngram"]] = Field(
        "model",
        description=(
            "Drafting mode (default: model).\n"
            "Options: model, disabled, mtp, dflash, eagle, ngram.\n"
            "In `model` mode, drafting is disabled if no draft_model_name is provided.\n"
            "ExllamaV2 (ReadyArt fork): `mtp` loads a Gemma-4 assistant drafter\n"
            "(e.g. google/gemma-4-31B-it-assistant) that cross-attends to the target's\n"
            "K/V. Works with the sp and mp tensor-parallel backends.\n"
            "For Qwen3.8-27B / Qwen3.5 (experimental), `mtp` with NO draft_model_name\n"
            "uses the model's built-in MTP drafter (mtp.* weights in the checkpoint).\n"
            "Built-in MTP is greedy-only and single-GPU/autosplit for now.\n"
            "`dflash` loads a DFlash block-diffusion drafter\n"
            "(e.g. z-lab/gemma-4-31B-it-DFlash) that drafts a whole block in one\n"
            "parallel pass, conditioned on the target's hidden states (FlashInfer\n"
            "attention). Requires the mp tensor-parallel backend and max_batch_size 1.\n"
            "A DFlash checkpoint is also auto-detected under `mtp` mode.\n"
            "`eagle` loads a Mistral-native EAGLE drafter\n"
            "(e.g. mistralai/Mistral-Medium-3.5-128B-EAGLE for Behemoth-128B-v3):\n"
            "fc(cat([embed, hidden])) + decoder layers with own per-row KV, shifted\n"
            "EAGLE pairing, shared target embed/lm_head. Supports the mp backend\n"
            "with multi-batch (B=1..4), INT8 KV/weights, draft graphs, sparse head\n"
            "and the prompt-cache cold tiers. Auto-detected under `mtp` mode\n"
            "(params.json + consolidated.safetensors).\n"
            "`ngram` is not supported by the exllamav2 fork paths."
        ),
    )
    # TODO: convert this to a pathlib.path?
    draft_model_dir: Optional[str] = Field(
        "models",
        description="Directory to look for draft models (default: models)",
    )
    draft_model_name: Optional[str] = Field(
        None,
        description=(
            "An initial draft model to load.\nEnsure the model is in the model directory."
        ),
    )
    draft_rope_scale: Optional[float] = Field(
        1.0,
        description=(
            "Rope scale for draft models (default: 1.0).\n"
            "Same as compress_pos_emb.\n"
            "Use if the draft model was trained on long context with rope."
        ),
    )
    draft_rope_alpha: Optional[float] = Field(
        None,
        description=(
            "Rope alpha for draft models (default: None).\n"
            'Same as alpha_value. Set to "auto" to auto-calculate.\n'
            "Leaving this value blank will either pull from the model "
            "or auto-calculate."
        ),
    )
    draft_cache_mode: Optional[CACHE_SIZES] = Field(
        "FP16",
        description=(
            "Cache mode for draft models to save VRAM (default: FP16).\n"
            f"Possible values: {str(CACHE_SIZES)[15:-1]}."
        ),
    )
    draft_gpu_split: List[float] = Field(
        default_factory=list,
        description=(
            "Array of VRAM sizes to split between GPUs, in GB (default: []).\n"
            "If this isn't filled in, the draft model is autosplit."
        ),
    )
    draft_num_tokens: Optional[int] = Field(
        None,
        description=(
            "Number of tokens to draft per iteration (default: draft model default)\n"
            "Recurrent (linear or sliding attention) models use more VRAM for longer drafts.\n"
            "This overhead multiplies with the max batch size, so for models with long drafts\n"
            "(e.g. DFlash with 15 tokens by default) shorter drafts may be preferable."
        ),
    )
    sparse_draft_head: Optional[int] = Field(
        0,
        description=(
            "Draft through a dynamic sparse LM head of this many vocabulary columns;\n"
            "0 uses the full head (default). Cuts draft latency for the MTP and DFlash\n"
            "drafters, which read a full-vocab head per draft step. Verification keeps\n"
            "the full head, so output is unaffected; a probe-based miss gate falls back\n"
            "to the full head if the subset misses too often. The column set follows\n"
            "token frequencies seen in prompts and generations, saved per model under\n"
            "~/.cache/exllamav2-fork/token_stats. Try 16384. ReadyArt exllamav2 fork\n"
            "MP paths only. The assistant/DFlash drafters use it single-sequence\n"
            "(ignored by their multi-batch scheduler); the built-in Qwen3.5/Qwen3.8\n"
            "MTP drafter supports it in both single-sequence and multi-batch."
        ),
    )
    ngram_match_min: Optional[int] = Field(
        2,
        description=(
            "Minimum match length for exllamav3 n-gram drafting (default: 2).\n"
            "Only used when draft_mode is ngram."
        ),
    )
    draft_device: Optional[int] = Field(
        0,
        description=(
            "Device for the MTP drafter (default: 0).\n"
            "ExllamaV2 ReadyArt fork only. The drafter is a single-device model even\n"
            "when the target runs tensor-parallel."
        ),
        ge=0,
    )
    mtp_draft_graph: Optional[bool] = Field(
        True,
        description=(
            "Capture the whole MTP draft window into one CUDA graph (default: True).\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_MTP_DRAFT_GRAPH.\n"
            "FlashInfer paged-decode attention + a GPU-resident embedding table\n"
            "(+2.7 GB on the draft device); draft steps chain on-device with no\n"
            "per-step host round trips. Measured ~68 tok/s generation on\n"
            "Gemma-4-31B-IT (4x3090 200W cap, temp 1, draft_num_tokens 3, ~1.3k ctx).\n"
            "Eager drafting remains the fallback if capture fails."
        ),
    )
    mtp_int8_weights: Optional[bool] = Field(
        False,
        description=(
            "DEPRECATED alias for mtp_weights: true = int8, false = fp16.\n"
            "Kept for existing configs; mtp_weights takes precedence when set.\n"
            "Sets EXL2_MTP_INT8_W. ExllamaV2 ReadyArt fork only. Per-output-row\n"
            "symmetric INT8 + fp16 scales, custom CUDA GEMV kernel (no Triton);\n"
            "halves the drafter's weight-read bandwidth (the m=1 GEMV floor).\n"
            "Draft tokens shift slightly (quantization error) -- speculative\n"
            "acceptance keeps the OUTPUT distribution exact; only the acceptance\n"
            "rate can move. fp16 weights are kept for the sparse head rebuild +\n"
            "fallback. Applies to the assistant AND the built-in Qwen3.5/Qwen3.8\n"
            "MTP drafters (prefill passes with >8 rows stay fp16)."
        ),
    )
    mtp_weights: Optional[Literal["f16", "fp16", "int8", "int4", "q6"]] = Field(
        None,
        description=(
            "MTP drafter weight precision (default: fp16). Overrides mtp_int8_weights.\n"
            "ExllamaV2 ReadyArt fork only. Sets EXL2_MTP_WEIGHTS. int8: symmetric\n"
            "INT8 weight-only GEMVs (assistant/built-in: per-output-row; EAGLE:\n"
            "per-group(128)), ~50% drafter weight VRAM. int4: per-group(32)\n"
            "symmetric INT4 (packed nibbles), ~72% weight VRAM — coarser weights,\n"
            "so draft acceptance can drop more than INT8; A/B against int8.\n"
            "q6: per-group(32) symmetric 6-bit (4 weights / 3 bytes), ~62% weight\n"
            "VRAM — between int8 and int4. Applies to DFlash too (block-dequant GEMM).\n"
            "Custom CUDA GEMV kernels (no Triton). Speculative acceptance keeps\n"
            "the OUTPUT distribution exact; only the acceptance rate can move.\n"
            "Applies to the assistant, EAGLE AND the built-in Qwen3.5/Qwen3.8 MTP\n"
            "drafters. Assistant/built-in keep fp16 originals for prefill (>8 rows)\n"
            "+ sparse-head rebuild; EAGLE drops them (W8A16 block-dequant prefill)."
        ),
    )
    sparse_weights: Optional[Literal["f16", "fp16", "int8", "int4", "q6"]] = Field(
        None,
        description=(
            "Sparse draft head subset weight precision (default: None = follow\n"
            "mtp_weights). ExllamaV2 ReadyArt fork only. Sets EXL2_SPARSE_WEIGHTS.\n"
            "Requires sparse_draft_head > 0. The frequency-subset vocab columns are\n"
            "re-quantized from fp16 head rows on every rebuild, so this is\n"
            "INDEPENDENT of the drafter layer precision: e.g. keep the drafter int8\n"
            "but the subset fp16 for maximum draft fidelity, or push the subset to\n"
            "int4/q6 for a smaller/faster master-local GEMV. int8: per-group(128)\n"
            "symmetric (per-row fallback when hidden % 128 != 0); int4: per-group(32)\n"
            "packed nibbles; q6: per-group(32) 6-bit (4 weights / 3 bytes).\n"
            "Custom CUDA GEMV kernels (no Triton).\n"
            "Verification always uses the target's FULL head, so the output\n"
            "distribution stays exact; only the acceptance rate can move.\n"
            "Applies to the assistant, EAGLE, built-in Qwen3.5/Qwen3.8 and DFlash\n"
            "sparse heads."
        ),
    )
    mtp_int8_kv: Optional[bool] = Field(
        False,
        description=(
            "INT8 MTP KV shadow (default: False). Sets EXL2_MTP_INT8_KV.\n"
            "ExllamaV2 ReadyArt fork only. The drafter's gathered FULL-layer target\n"
            "K/V shadow gets an INT8 copy (per-(token,head) scales) read by the int8\n"
            "flash-decode kernel -- halves the long-context cross-attention KV read.\n"
            "SWA rings stay fp16. Adds ~50% of the full-layer shadow VRAM on the draft\n"
            "device. Independent of the target's kv_cache_int8. For the built-in\n"
            "Qwen3.5/Qwen3.8 MTP drafter the same flag quantizes its OWN draft KV\n"
            "(T=1 draft steps read INT8; multi-token prefill/commit stays fp16)."
        ),
    )
    mtp_kv_cache: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "EAGLE drafter OWN-KV precision, both K and V (default: fp16, or int8\n"
            "when mtp_int8_kv is true). Sets EXL2_EAGLE_KV. Overrides mtp_int8_kv.\n"
            "ExllamaV2 ReadyArt fork only. Same options as the target's kv_cache:\n"
            "fp16 / int8 (q8) / q6 / int4. The quantized copy is PRIMARY (no fp16\n"
            "shadow alongside); fp16 buffers exist only as transient prefill\n"
            "staging. q6/int4 use per-group(32) scales (EXL2_EAGLE_KV_Q_GROUP);\n"
            "int8 keeps EXL2_EAGLE_KV_GROUP (default 32). K and V can be set\n"
            "independently with mtp_kv_cache_k / mtp_kv_cache_v.\n"
            "NOTE: the Gemma-4 assistant drafter has no own KV (it cross-attends\n"
            "to the target's live KV) -- for it, the target's kv_cache / swa_kv_cache\n"
            "settings are what matter, and a non-int8 target precision gathers to\n"
            "the drafter as fp16."
        ),
    )
    mtp_kv_cache_k: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "EAGLE drafter OWN-K precision, independent of V (default: follows\n"
            "mtp_kv_cache). Sets EXL2_EAGLE_KV_K. ExllamaV2 ReadyArt fork only."
        ),
    )
    mtp_kv_cache_v: Optional[Literal["fp16", "f16", "int8", "q8", "q6", "int4", "q4"]] = Field(
        None,
        description=(
            "EAGLE drafter OWN-V precision, independent of K (default: follows\n"
            "mtp_kv_cache). Sets EXL2_EAGLE_KV_V. ExllamaV2 ReadyArt fork only."
        ),
    )
    mtp_tp: Optional[bool] = Field(
        True,
        description=(
            "Distribute the MTP drafter's full vocab head across the tensor-parallel\n"
            "ranks (default: True). Sets EXL2_MTP_TP. ExllamaV2 ReadyArt fork only,\n"
            "MP backend. Instead of keeping a full lm_head copy on the master GPU, the\n"
            "head is sharded over the ranks' vocab ranges and the rare full-head uses\n"
            "(sparse-head probe / rebuild / full-head fallback) fan out via the worker\n"
            "collective. The hot draft path keeps the sparse subset on the master, so\n"
            "generation speed is unchanged. Reclaims the full-head VRAM on the master\n"
            "(~3.6 GB Qwen3.8 built-in; ~0.8 GB Gemma-4 assistant). Requires\n"
            "tensor_parallel + mp. The drafter CUDA graph coexists with this: the hot\n"
            "sparse-subset draft path stays graphed on the master; the rare full-head\n"
            "fan-out (probe / rebuild / fallback) runs eager outside the graph."
        ),
    )
    eagle_verify: Optional[bool] = Field(
        None,
        description=(
            "Run a load-time EAGLE verification warmup (default: unset = keep the\n"
            "launch env EXL2_EAGLE_VERIFY). Sets\n"
            "EXL2_EAGLE_VERIFY. ExllamaV2 ReadyArt fork only, EAGLE drafter. On the\n"
            "loaded server it prefills a fixed prompt and logs two checks: (1) the\n"
            "drafter's head(normed(target_states)) reproduces the target's own logits\n"
            "(cosine ~1 / argmax match) -- verifies the EAGLE IMPLEMENTATION (state\n"
            "plumbing + norm + head), independent of the finetune; (2) drafter drafts\n"
            "vs the target's OWN greedy continuation -- the acceptance signal. If (1)\n"
            "passes but (2) is zero, the drafter is correct but mismatched to this\n"
            "target (e.g. a base-trained EAGLE head on a finetune); if (1) fails, it\n"
            "is an implementation fault. Look for '[eagle-verify]' lines in the log."
        ),
    )


class SamplingConfig(BaseConfigModel):
    """Options for Sampling"""

    override_preset: Optional[str] = Field(
        None,
        description=(
            "Select a sampler override preset (default: None).\n"
            "Find this in the sampler-overrides folder.\n"
            "This overrides default fallbacks for sampler values "
            "that are passed to the API.\n"
            "NOTE: safe_defaults preset provides a fallback for frontends "
            "that do not pass sampling params.\n"
            "Remove it if not necessary."
        ),
    )
    ban_regex: Optional[List[str]] = Field(
        default_factory=list,
        description=(
            "Regex patterns hard-banned from the GENERATED text (default: [] = off).\n"
            "Proactive logit masking: tokens that would complete a banned pattern are\n"
            "masked before sampling -- no backtracking/regeneration, and it works with\n"
            "tensor parallel + MTP speculative decoding + multi-batch. Patterns are\n"
            "case-insensitive (IGNORECASE | MULTILINE | DOTALL); typographic apostrophes\n"
            "are folded to '. Enforcement window: the last 512 characters of generated\n"
            "text (patterns with unbounded repetition can only match within it).\n"
            "Per-request override: send \"ban_regex\" in the request body (string or list).\n"
            "A sampler override preset's ban_regex takes precedence over this list.\n"
            "Requires the 'regex' Python module. Example (antislop \"not X but Y\" list):\n"
            "ban_regex:\n"
            '  - "\\\\bnot\\\\s+(?:just|only|merely)?\\\\s*(?:(?!but\\\\b|[.?!]).){1,50}?'
            '[,;:—–-]?\\\\s*but\\\\s+(?:also\\\\s+)?"'
        ),
    )
    ban_regex_file: Optional[str] = Field(
        None,
        description=(
            "Optional path to a YAML/JSON file holding a list of ban_regex patterns\n"
            "(e.g. an operator antislop regex list). Loaded at config parse and merged\n"
            "into ban_regex (exact duplicates removed, existing ban_regex order kept).\n"
            "The file may be a bare list of pattern strings or a mapping with a\n"
            "'ban_regex' / 'patterns' list. Missing/unreadable file -> warning, skipped.\n"
            "Per-request ban_regex and sampler override presets still take precedence."
        ),
    )
    ban_slop: Optional[List[str]] = Field(
        default_factory=list,
        description=(
            "Slop word/phrase list hard-banned from the GENERATED text (default: [] = off).\n"
            "Proactive logit masking: tokens that would complete a banned phrase are masked\n"
            "before sampling -- no backtracking/regeneration, and it works with tensor\n"
            "parallel + MTP speculative decoding + multi-batch. Exact phrase matching,\n"
            "case-insensitive; typographic apostrophes/quotes are folded to ASCII. Word-\n"
            "boundary aware: a banned word does not fire inside a longer word (\"cat\" does\n"
            "not ban \"cation\"); a match left provisional at the text end is finalized only\n"
            "by a non-word char. Aho-Corasick based: per-position cost is flat in list size.\n"
            "Per-request override: send \"ban_slop\" in the request body (string or list).\n"
            "A sampler override preset's ban_slop takes precedence over this list.\n"
            "Example (antislop word/phrase list):\n"
            "ban_slop:\n"
            '  - "delve"\n'
            '  - "a testament to"\n'
            '  - "ever-evolving landscape"'
        ),
    )
    ban_slop_file: Optional[str] = Field(
        None,
        description=(
            "Optional path to a YAML/JSON file holding a list of ban_slop phrases\n"
            "(e.g. an operator antislop word list). Loaded at config parse and merged\n"
            "into ban_slop (exact duplicates removed, existing ban_slop order kept).\n"
            "The file may be a bare list of phrase strings, a mapping with a\n"
            "'ban_slop' / 'phrases' list, or an antislop-style [[phrase, score], ...]\n"
            "list (the phrase is the first element). Missing/unreadable file -> warning,\n"
            "skipped. Per-request ban_slop and sampler override presets still take precedence."
        ),
    )

    @model_validator(mode="after")
    def _merge_ban_regex_file(self):
        path = self.ban_regex_file
        if not path:
            return self
        import json
        import os
        if not os.path.isfile(path):
            print(f"[config] ban_regex_file not found: {path}; skipping", flush=True)
            return self
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            try:
                import yaml
                data = yaml.safe_load(text)
            except Exception:
                data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("ban_regex") or data.get("patterns") or []
            if not isinstance(data, list):
                raise ValueError("expected a list of pattern strings")
            pats = [p for p in data if isinstance(p, str) and p]
        except Exception as ex:
            print(f"[config] ban_regex_file {path} unreadable ({ex}); skipping", flush=True)
            return self
        merged = list(self.ban_regex or [])
        added = 0
        for p in pats:
            if p not in merged:
                merged.append(p)
                added += 1
        self.ban_regex = merged
        print(f"[config] ban_regex_file {path}: +{added} patterns "
              f"({len(merged)} total, duplicates skipped)", flush=True)
        return self

    @model_validator(mode="after")
    def _merge_ban_slop_file(self):
        path = self.ban_slop_file
        if not path:
            return self
        import json
        import os
        if not os.path.isfile(path):
            print(f"[config] ban_slop_file not found: {path}; skipping", flush=True)
            return self
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            try:
                import yaml
                data = yaml.safe_load(text)
            except Exception:
                data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("ban_slop") or data.get("phrases") or []
            if not isinstance(data, list):
                raise ValueError("expected a list of phrases")
            phrases = []
            for item in data:
                # bare string, or antislop-style [phrase, score] pair
                if isinstance(item, str):
                    p = item
                elif isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
                    p = item[0]
                else:
                    continue
                if p:
                    phrases.append(p)
        except Exception as ex:
            print(f"[config] ban_slop_file {path} unreadable ({ex}); skipping", flush=True)
            return self
        merged = list(self.ban_slop or [])
        added = 0
        for p in phrases:
            if p not in merged:
                merged.append(p)
                added += 1
        self.ban_slop = merged
        print(f"[config] ban_slop_file {path}: +{added} phrases "
              f"({len(merged)} total, duplicates skipped)", flush=True)
        return self


class LoraInstanceModel(BaseConfigModel):
    """Model representing an instance of a Lora."""

    name: Optional[str] = None
    scaling: float = Field(1.0, ge=0)
    force_answer_channel: bool = Field(
        False,
        description=(
            "Muse only. Prefill the ANSWER recipient instead of the thought recipient, so "
            "generation starts in the answer channel. For tunes that write their reply "
            "inside the thought channel and never open the answer channel (reasoning:false "
            "and enable_thinking:false do not help those, because the model itself picks "
            "the thought recipient). NOTE: this DISABLES thinking for the request. "
            "Use force_thought_transition instead to keep thinking."
        ),
    )
    force_thought_transition: int = Field(
        0,
        ge=0,
        description=(
            "Muse only. Keep thinking, but guarantee the transition out of it: cap the "
            "thought channel at this many tokens, then force the closer + answer recipient "
            "so the reply lands in the answer channel. For tunes that answer inside the "
            "thought channel and end the turn there -- a large reasoning_budget_tokens never "
            "fires because generation stops first. 0 = off. An explicit per-request "
            "reasoning_budget_tokens still wins. Requires model.reasoning: true."
        ),
    )


class LoraConfig(BaseConfigModel):
    """Options for Loras"""

    # TODO: convert this to a pathlib.path?
    lora_dir: Optional[str] = Field(
        "loras", description="Directory to look for LoRAs (default: loras)."
    )
    loras: Optional[List[LoraInstanceModel]] = Field(
        None,
        description=(
            "List of LoRAs to load and associated scaling factors "
            "(default scale: 1.0). All loaded LoRAs apply to the main model "
            "simultaneously, each at its own scaling (combine mode).\n"
            "For the YAML file, add each entry as a YAML list:\n"
            "- name: lora1\n"
            "  scaling: 1.0"
        ),
    )
    per_request_routing: bool = Field(
        False,
        description=(
            "Legacy per-request LoRA routing: each loaded adapter is exposed "
            "as a routable model name and the request's model field selects "
            "one adapter (or base) per job. Default false = combine mode: all "
            "loaded LoRAs apply to the main model at their configured scaling."
        ),
    )


class EmbeddingsConfig(BaseConfigModel):
    """
    Options for embedding models and loading.
    NOTE: Embeddings requires the "extras" feature to be installed
    Install it via "pip install .[extras]"
    """

    # TODO: convert this to a pathlib.path?
    embedding_model_dir: Optional[str] = Field(
        "models",
        description=("Directory to look for embedding models (default: models)."),
    )
    embeddings_device: Optional[Literal["cpu", "auto", "cuda"]] = Field(
        "cpu",
        description=(
            "Device to load embedding models on (default: cpu).\n"
            "Possible values: cpu, auto, cuda.\n"
            "NOTE: It's recommended to load embedding models on the CPU.\n"
            "If using an AMD GPU, set this value to 'cuda'."
        ),
    )
    embedding_model_name: Optional[str] = Field(
        None,
        description="An initial embedding model to load alongside the main model.",
    )
    embedding_backend: Optional[Literal["auto", "native", "infinity"]] = Field(
        "auto",
        description=(
            "Embedding backend (default: auto).\n"
            "auto: embedding_gemma2 models use the native CPU-first backend "
            "(no extras required); other models use infinity-emb.\n"
            "native: force the native backend (embedding_gemma2 only).\n"
            "infinity: force infinity-emb (requires the extras feature)."
        ),
    )
    embeddings_gpu_layers: Optional[int] = Field(
        0,
        description=(
            "Number of trailing EmbeddingGemma-2 transformer layers to offload "
            "to VRAM (default: 0 = pure CPU/RAM). The final norm + embedding "
            "projection follow the last layer. The embed table and PLE "
            "projection always stay in RAM.\n"
            "When the main model uses tensor parallelism (MP/SP/native TP), "
            "offloaded layers are TP-sharded across the same GPUs so no single "
            "card holds the whole embedding model. Non-master GPUs pay a "
            "~300 MiB CUDA context in the master process on first use.\n"
            "embeddings_device: cuda overrides this to all layers."
        ),
    )
    embeddings_int8: Optional[bool] = Field(
        False,
        description=(
            "Load EmbeddingGemma-2 weights as weight-only INT8 "
            "(per-output-channel scales; default: False). Cuts RAM/VRAM ~4x "
            "vs fp32 with a small quality cost; compute stays fp32 (CPU) / "
            "bf16 (GPU)."
        ),
    )
    embeddings_cpu_threads: Optional[int] = Field(
        0,
        description=(
            "Torch intra-op threads for CPU embedding forwards "
            "(default: 0 = torch's default, typically the physical core count). "
            "Forwards run on a dedicated worker thread so generation is never "
            "blocked by the event loop."
        ),
    )
    embeddings_max_seq_len: Optional[int] = Field(
        2048,
        description=(
            "Max tokens per embedding input (default: 2048; the model supports "
            "up to 8192). Longer inputs are truncated. Attention memory grows "
            "quadratic in this value on the CPU path."
        ),
    )
    embeddings_max_concurrent: Optional[int] = Field(
        0,
        description=(
            "Max embedding requests running at the same time server-wide "
            "(default: 0 = unlimited). Requests over the cap are rejected "
            "immediately with 429 + Retry-After."
        ),
    )
    embeddings_max_concurrent_per_key: Optional[int] = Field(
        0,
        description=(
            "Max embedding requests running at the same time per API key "
            "(default: 0 = unlimited). Auth-disabled traffic shares one "
            "anonymous bucket. Requests over the cap get 429 + Retry-After."
        ),
    )


class RerankConfig(BaseConfigModel):
    """Options for the native cross-encoder reranker (DeBERTa-v2).

    Runs concurrently with the main generation model and the embedding model.
    """

    rerank_model_dir: Optional[str] = Field(
        "models",
        description=("Directory to look for rerank models (default: models)."),
    )
    rerank_model_name: Optional[str] = Field(
        None,
        description=(
            "An initial rerank model to load alongside the main model "
            "(e.g. mxbai-rerank-xsmall-v1). Serves /rerank and /v1/rerank."
        ),
    )
    rerank_device: Optional[Literal["cpu", "cuda"]] = Field(
        "cpu",
        description=(
            "Device to load the rerank model on (default: cpu).\n"
            "cpu: CPU/RAM primary (recommended). cuda: all layers on GPU "
            "(overrides rerank_gpu_layers)."
        ),
    )
    rerank_gpu_layers: Optional[int] = Field(
        0,
        description=(
            "Number of trailing reranker transformer layers to offload to VRAM "
            "(default: 0 = pure CPU/RAM). The pooler + classifier head follow "
            "the last layer. The word-embedding table always stays in RAM.\n"
            "When the main model uses tensor parallelism (MP/SP/native TP), "
            "offloaded layers are TP-sharded across the same GPUs so no single "
            "card holds the whole reranker. Non-master GPUs pay a ~300 MiB "
            "CUDA context in the master process on first use."
        ),
    )
    rerank_int8: Optional[bool] = Field(
        False,
        description=(
            "Load reranker weights as weight-only INT8 (per-output-channel "
            "scales; default: False). Cuts RAM/VRAM ~4x vs fp32 with a small "
            "quality cost; compute stays fp32 (CPU) / bf16 (GPU)."
        ),
    )
    rerank_cpu_threads: Optional[int] = Field(
        0,
        description=(
            "Torch intra-op threads for CPU rerank forwards "
            "(default: 0 = auto, min(16, cores)). Forwards run on a dedicated "
            "worker thread so generation is never blocked by the event loop."
        ),
    )
    rerank_max_seq_len: Optional[int] = Field(
        512,
        description=(
            "Max tokens per query+document pair (default: 512, the model's "
            "trained length). Longer pairs are truncated. Attention memory "
            "grows quadratic in this value on the CPU path."
        ),
    )
    rerank_max_concurrent: Optional[int] = Field(
        0,
        description=(
            "Max rerank requests running at the same time server-wide "
            "(default: 0 = unlimited). Requests over the cap are rejected "
            "immediately with 429 + Retry-After."
        ),
    )
    rerank_max_concurrent_per_key: Optional[int] = Field(
        0,
        description=(
            "Max rerank requests running at the same time per API key "
            "(default: 0 = unlimited). Auth-disabled traffic shares one "
            "anonymous bucket. Requests over the cap get 429 + Retry-After."
        ),
    )


class VisionConfig(BaseConfigModel):
    """Options for the native Gemma-4 vision tower (mmproj-style separate artifact).

    Loads a separate vision weight quant alongside the main EXL2.5 text model and
    runs concurrently with it. IMAGE ONLY -- video and audio are rejected.
    """

    vision_model_dir: Optional[str] = Field(
        "models",
        description=("Directory to look for vision mmproj artifacts (default: models)."),
    )
    vision_model_name: Optional[str] = Field(
        None,
        description=(
            "A vision mmproj directory to load alongside the main model "
            "(e.g. gemma-4-31B-vision-mmproj). Built from a HF checkpoint with "
            "backends/vision/convert_mmproj.py. Enables image input on chat completions."
        ),
    )
    vision_device: Optional[Literal["cpu", "cuda"]] = Field(
        "cpu",
        description=(
            "Device to run the vision tower on (default: cpu). cpu: CPU/RAM primary. "
            "cuda: all layers on GPU (overrides vision_gpu_layers)."
        ),
    )
    vision_gpu_layers: Optional[int] = Field(
        0,
        description=(
            "Number of trailing vision encoder layers to offload to VRAM "
            "(default: 0 = pure CPU/RAM). The pooler + projector follow the last "
            "layer; the patch embedder + position table always stay in RAM. When the "
            "main model uses tensor parallelism (MP), offloaded layers are TP-sharded "
            "across the same GPUs. Non-master GPUs pay a ~300 MiB CUDA context."
        ),
    )
    vision_weights: Optional[Literal["fp16", "int8", "q6", "int4"]] = Field(
        "fp16",
        description=(
            "Weight-only precision for the vision tower (default: fp16 = dense). "
            "int8: per-output-channel (~2x smaller). q6/int4: per-group symmetric "
            "(~2.7x / ~4x smaller). Compute stays fp32 (CPU) / bf16 (GPU)."
        ),
    )
    vision_cpu_threads: Optional[int] = Field(
        0,
        description=(
            "Torch intra-op threads for CPU vision forwards "
            "(default: 0 = auto, min(16, cores)). Forwards run on a dedicated "
            "worker thread so generation is never blocked by the event loop."
        ),
    )
    vision_max_soft_tokens: Optional[int] = Field(
        280,
        description=(
            "Soft-token cap per image (default: 280). One of 70/140/280/560/1120. "
            "The actual count is variable, set by the image's aspect-ratio-preserving "
            "resize into the patch budget (an image never exceeds this cap)."
        ),
    )
    vision_max_images_per_prompt: Optional[int] = Field(
        0,
        description=(
            "Max images a single prompt may process (default: 0 = unlimited). "
            "Prompts over the cap are rejected with 400. Abuse guard."
        ),
    )
    vision_max_concurrent: Optional[int] = Field(
        0,
        description=(
            "Max image-processing requests running at the same time server-wide "
            "(default: 0 = unlimited). Over-cap requests get 429 + Retry-After."
        ),
    )
    vision_max_concurrent_per_key: Optional[int] = Field(
        0,
        description=(
            "Max image-processing requests running at the same time per API key "
            "(default: 0 = unlimited). Auth-disabled traffic shares one anonymous "
            "bucket. Over-cap requests get 429 + Retry-After."
        ),
    )
    vision_rate_limit: Optional[int] = Field(
        0,
        description=(
            "Server-wide rate limit: max images processed per rolling "
            "vision_rate_window seconds (default: 0 = unlimited). Over-limit "
            "requests get 429 + Retry-After."
        ),
    )
    vision_rate_limit_per_key: Optional[int] = Field(
        0,
        description=(
            "Per-API-key rate limit: max images processed per rolling "
            "vision_rate_window seconds (default: 0 = unlimited). Auth-disabled "
            "traffic shares one anonymous bucket. Over-limit requests get 429."
        ),
    )
    vision_rate_window: Optional[int] = Field(
        60,
        description=("Rolling window in seconds for the vision rate limits (default: 60)."),
    )


class MemoryConfig(BaseConfigModel):
    """Options for development and experimentation"""

    sysmem_recurrent_cache: Optional[int] = Field(
        4096,
        description=("Max size of recurrent cache in system memory, in MB (default: 4096)"),
    )
    cuda_malloc_async: Optional[bool] = Field(
        True,
        description=(
            "Use cudaMallocAsync backend in Torch (default: True).\n"
            "Enabling this is generally preferable, but it may cause issues with certain\n"
            "workloads. Try disabling it if you experience intermittent OoM errors. If\n"
            "False, Torch will use the allocator defined by the system env"
        ),
    )


class DeveloperConfig(BaseConfigModel):
    """Options for development and experimentation"""

    unsafe_launch: Optional[bool] = Field(
        False,
        description=(
            "Skip Exllamav2 version check (default: False).\n"
            "WARNING: It's highly recommended to update your dependencies rather "
            "than enabling this flag."
        ),
    )
    disable_request_streaming: Optional[bool] = Field(
        False, description="Disable API request streaming (default: False)."
    )
    realtime_process_priority: Optional[bool] = Field(
        False,
        description=(
            "Set process to use a higher priority.\n"
            "For realtime process priority, run as administrator or sudo.\n"
            "Otherwise, the priority will be set to high."
        ),
    )
    seqlog: Optional[bool] = Field(
        False,
        description=("Enable extremely verbose seqlog logging, requires a running Seq server"),
    )
    seqlog_server_url: Optional[str] = Field(
        "http://localhost:5341",
        description=("Seq server url:port"),
    )
    seqlog_api_key: Optional[str] = Field(
        None,
        description=("Seq server API key (default: None)"),
    )
    hot_reload: Optional[bool] = Field(
        False,
        description=(
            "DEV ONLY: watch exllamav2/tabby Python sources and hot-reload changed "
            "modules onto the live model without a restart (weights/KV preserved, "
            "CUDA graphs recaptured, TP workers synced). Method-level edits apply "
            "live; structural changes (new ctor attributes, config/arch, C++/CUDA) "
            "still need a restart. Default: False."
        ),
    )
    hot_reload_interval: Optional[float] = Field(
        1.0,
        description=("Hot-reload source poll interval in seconds (default: 1.0)."),
    )


class BeavernetConfig(BaseConfigModel):
    """Options for sharing this instance on BeaverNet (https://net.beaverai.org)"""

    enable: Optional[bool] = Field(
        False,
        description=(
            "Share this instance on BeaverNet over an outgoing WebSocket (default: False).\n"
            "No public URL, tunnel or open port is needed: BeaverNet sends requests down\n"
            "the connection and this server answers them locally. Requires api_key.\n"
            "Docs: docs/sharing.md (BeaverNet section)."
        ),
    )
    api_key: Optional[str] = Field(
        None,
        description=(
            "Your BeaverNet account key (bn-...). Create an account and copy the key\n"
            "from https://net.beaverai.org/account. Treat it like a password: anyone\n"
            "holding it can use the account."
        ),
    )
    url: Optional[str] = Field(
        "wss://net.beaverai.org/v1/agent",
        description="BeaverNet agent WebSocket URL (default: wss://net.beaverai.org/v1/agent).",
    )
    max_inflight: Optional[int] = Field(
        8,
        ge=1,
        le=64,
        description=(
            "Maximum requests BeaverNet may have in flight on this connection (default: 8).\n"
            "Requests beyond the server's batch capacity queue inside tabbyAPI as usual."
        ),
    )
    auto_register: Optional[bool] = Field(
        True,
        description=(
            "Automatically select the loaded model on the BeaverNet upstream (default: True).\n"
            "The model stays UNLISTED (private) unless listed is set; listing is what makes\n"
            "it publicly callable. Re-checks every 60 s so model swaps stay in step."
        ),
    )
    listed: Optional[bool] = Field(
        False,
        description=(
            "Register the model as listed = publicly callable by anyone (default: False).\n"
            "Leave off while developing; flip on the dashboard or set true to share publicly."
        ),
    )
    max_reprocess_tokens: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Hard cap on FULL from-scratch prompt prefills for requests "
            "routed by the BeaverNet agent (default: 0 = fall back to "
            "model.max_reprocess_tokens). Prompt length itself is not "
            "capped; partial reuse / continuations are never gated, so "
            "conversations may grow past this cap incrementally. When > 0, "
            "a BeaverNet request whose prompt would prefill from scratch "
            "above this many tokens is rejected with HTTP 400 "
            "(full_reprocess_disabled), regardless of the global cap. "
            "Captured per job in model.py; enforced by _reprocess_gate."
        ),
    )
    max_seq_len: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Separate total-context limit (prompt + generation) for requests "
            "routed by the BeaverNet agent (default: 0 = use model.max_seq_len). "
            "ONLY applies with the unified K/V cache (model.unified_kv_cache): "
            "BeaverNet lineages draw from the SAME shared pool but are capped at "
            "this depth, so they allocate fewer pages and cannot crowd out the "
            "main slots' full context — no extra VRAM. A BeaverNet prompt longer "
            "than this is rejected with HTTP 400 (context_length_exceeded); "
            "generation is clamped so prompt + new tokens stays within the limit. "
            "Main (non-BeaverNet) slots keep model.max_seq_len. Captured per job "
            "in model.py; enforced at request validation + the generation cap."
        ),
    )
    new_upstream: Optional[bool] = Field(
        False,
        description=(
            "Always create a new upstream instead of reattaching to this machine's\n"
            "existing one (default: False). Use if the upstream is connected from\n"
            "another machine (close code 4006)."
        ),
    )


class WebConfig(BaseConfigModel):
    """Options for the built-in landing page, live statistics and API-key registration"""

    enable: Optional[bool] = Field(
        True,
        description=(
            "Serve the built-in landing page at / (default: True).\n"
            "Shows the loaded model, live server statistics/graphs, slot activity,\n"
            "queue status, cache usage and the API-key registration form. Works via\n"
            "domain name and direct IP alike (all URLs are relative). The admin\n"
            "console lives at /admin (admin key required). Set false to disable the\n"
            "page and the /v1/web/* endpoints entirely."
        ),
    )
    sync_enable: Optional[bool] = Field(
        True,
        description=(
            "Enable the chat's optional end-to-end-encrypted server sync\n"
            "(/v1/web/sync/*, default: True). The browser derives an AES key from a\n"
            "user passphrase; the server stores only opaque ciphertext + a public\n"
            "salt, never the passphrase or plaintext. Per-key storage quota applies\n"
            "(sync_default_quota_mb; per-key override via /v1/auth/keys/sync-quota).\n"
            "Requires web.enable. Set false to disable the sync endpoints (404)."
        ),
    )
    sync_dir: Optional[str] = Field(
        "sync_store",
        description=(
            "Directory for encrypted sync blobs (default: sync_store), relative to\n"
            "the working directory. Each API key gets an isolated subdirectory named\n"
            "by the sha256 of its key (the raw key is never stored)."
        ),
    )
    sync_default_quota_mb: Optional[int] = Field(
        1024,
        ge=0,
        description=(
            "Default per-key encrypted-sync storage quota in MB (default: 1024 = 1 GB,\n"
            "0 = unlimited). Overridable per key via POST /v1/auth/keys/sync-quota.\n"
            "PUTs that would exceed the quota are rejected with 507."
        ),
    )
    title: Optional[str] = Field(
        "TabbyAPI",
        description="Landing page title shown in the header and browser tab (default: TabbyAPI).",
    )
    tagline: Optional[str] = Field(
        "",
        description="Short tagline under the title (default: empty). Example: 'Community LLM inference'.",
    )
    announcement: Optional[str] = Field(
        "",
        description=(
            "Optional announcement banner on the landing page (default: empty = hidden).\n"
            "Plain text only; rendered as text, never HTML."
        ),
    )
    discord_url: Optional[str] = Field(
        "",
        description=(
            "Discord invite URL shown on the registration card (default: empty = hidden).\n"
            "Visitors are told to join the Discord for access. Must be an https:// URL."
        ),
    )
    accent_color: Optional[str] = Field(
        "#e8a33d",
        description="Accent color for the page theme, hex #rrggbb (default: #e8a33d).",
    )
    background_video: Optional[str] = Field(
        "",
        description=(
            "Landing page background video (default: empty = the bundled ReadyArt\n"
            "scene loop). Set to 'off' for no video (the poster still shows instead),\n"
            "or to a video path/URL to use your own, e.g. /web/static/bg/my.mp4.\n"
            "The page CSP only allows same-origin media, so host the file on this\n"
            "server (drop it under endpoints/web/static/). Landing page only —\n"
            "chat and admin are unaffected."
        ),
    )
    background_poster: Optional[str] = Field(
        "",
        description=(
            "Poster/fallback still for the landing background (default: empty = the\n"
            "bundled poster). Shown while the video loads, on reduced-motion/small\n"
            "screens, and as the static background when background_video is 'off'.\n"
            "Same-origin path/URL, e.g. /web/static/bg/my.webp."
        ),
    )
    logo: Optional[str] = Field(
        "",
        description=(
            "Landing page logo image (default: empty = the bundled ReadyArt mark).\n"
            "Shown in the header brand and used as the favicon. Same-origin path/URL,\n"
            "e.g. /web/static/icons/mylogo.png (the page CSP only allows same-origin\n"
            "images). Landing page only — chat and admin are unaffected."
        ),
    )
    footer: Optional[str] = Field(
        "",
        description="Optional footer text on the landing page (default: empty). Plain text.",
    )
    show_stats: Optional[bool] = Field(
        True,
        description=(
            "Show the live statistics/graphs section on the landing page (default: True).\n"
            "When false, /v1/web/stats answers 404 and the page hides all graphs."
        ),
    )
    registration_enable: Optional[bool] = Field(
        True,
        description=(
            "Enable the API-key registration form (default: True).\n"
            "Registrations ALWAYS require manual admin approval at /admin; approved\n"
            "keys are text-only (vision/rerank/embeddings access must be granted per\n"
            "key by an admin). Anti-bot: proof-of-work challenge + honeypot + minimum\n"
            "fill time + per-IP and global caps."
        ),
    )
    pow_bits: Optional[int] = Field(
        18,
        ge=8,
        le=26,
        description=(
            "Proof-of-work difficulty for registration, in leading zero bits of\n"
            "sha256(seed:nonce) (default: 18 ≈ a fraction of a second in a browser).\n"
            "Raise to slow bots further; 26 is the maximum."
        ),
    )
    max_pending_registrations: Optional[int] = Field(
        25,
        ge=1,
        description=(
            "Global cap on pending (unreviewed) registrations (default: 25).\n"
            "New submissions are rejected with 429 while the cap is reached."
        ),
    )
    registrations_per_ip_per_day: Optional[int] = Field(
        3,
        ge=1,
        description="Maximum registration submissions per IP per 24 h (default: 3).",
    )
    min_fill_ms: Optional[int] = Field(
        3000,
        ge=0,
        description=(
            "Minimum time between loading the registration form and submitting it,\n"
            "in milliseconds (default: 3000). Faster submissions are rejected as bots."
        ),
    )
    unused_key_days: Optional[int] = Field(
        14,
        ge=0,
        description=(
            "Automatically remove user API keys unused for this many days (default: 14,\n"
            "0 = disabled). Usage is timestamped per key (key_usage.yml); the legacy\n"
            "api_key/admin_key are never auto-removed. Keys with no recorded usage get\n"
            "a full grace period from the first sweep."
        ),
    )
    trust_proxy: Optional[bool] = Field(
        False,
        description=(
            "Trust X-Forwarded-For for client-IP rate limiting (default: False).\n"
            "ONLY enable behind a trusted reverse proxy that overwrites the header;\n"
            "otherwise clients can spoof it to evade registration rate limits."
        ),
    )
    regex_descriptions: Optional[List[str]] = Field(
        default_factory=list,
        description=(
            "Optional human-readable descriptions for sampling.ban_regex patterns,\n"
            "shown on the landing page INSTEAD of the raw regexes (default: empty =\n"
            "auto-generated short summaries). One string per pattern, in order; a\n"
            "shorter list falls back to auto summaries for the remaining patterns."
        ),
    )
    vote_enable: Optional[bool] = Field(
        True,
        description=(
            "Community model switching (default: True). Logged-in API-key users can\n"
            "propose a model switch once per vote_cooldown seconds; if no other user\n"
            "is active it applies immediately, otherwise a vote opens and a strict\n"
            "majority of the active users must agree within vote_duration seconds.\n"
            "The admin console can switch at any time without limits. The switch is\n"
            "on the fly (unload + load in-process, no server restart). Anonymous\n"
            "visitors can watch but never vote."
        ),
    )
    vote_active_window: Optional[int] = Field(
        600,
        ge=10,
        description=(
            "A user counts as active for model-switch votes if their key made an\n"
            "API request within this many seconds (default: 600 = 10 minutes)."
        ),
    )
    vote_duration: Optional[int] = Field(
        300,
        ge=10,
        description=(
            "How long a model-switch vote stays open before expiring, in seconds\n"
            "(default: 300 = 5 minutes). The proposer's cooldown still applies."
        ),
    )
    vote_cooldown: Optional[int] = Field(
        3600,
        ge=0,
        description=(
            "Minimum seconds between model-switch proposals per API key\n"
            "(default: 3600 = 1 hour). Admin keys are exempt."
        ),
    )

    @field_validator("accent_color")
    def accent_color_validator(cls, v):
        if v is None:
            return v
        v = v.strip()
        if len(v) != 7 or v[0] != "#" or any(c not in "0123456789abcdefABCDEF" for c in v[1:]):
            raise ValueError("accent_color must be a hex color like #e8a33d")
        return v

    @field_validator("discord_url")
    def discord_url_validator(cls, v):
        if v is None or v == "":
            return v
        if not v.startswith("https://"):
            raise ValueError("discord_url must be an https:// URL")
        return v


class KeyLimitsConfig(BaseConfigModel):
    """Default per-API-key abuse limits (0 = unlimited). Individual user keys can
    override each value via POST /v1/auth/keys/limits (stored in api_tokens.yml).
    The legacy api_key/admin_key are always exempt."""

    default_max_tokens: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Default cap on generated tokens per request for user keys (default: 0 =\n"
            "unlimited). Explicit max_tokens above the cap is rejected with 400;\n"
            "auto-filled lengths are clamped. Per-key override: max_tokens."
        ),
    )
    default_max_prompt_tokens: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Default cap on prompt context size (tokens) for user keys (default: 0 =\n"
            "unlimited, still bounded by the model context). Larger prompts are\n"
            "rejected with 400. Per-key override: max_prompt_tokens."
        ),
    )
    default_token_budget_per_min: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Default budget of UNCACHED input (prompt) tokens per rolling minute for\n"
            "user keys (default: 0 = unlimited). Cached prompt-cache hits are free.\n"
            "Charged at request completion; exceeding answers 429 + Retry-After.\n"
            "Per-key override: token_budget_per_min."
        ),
    )
    default_token_budget_per_hour: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Default budget of UNCACHED input tokens per rolling hour for user keys\n"
            "(default: 0 = unlimited). Per-key override: token_budget_per_hour."
        ),
    )
    default_rate_per_sec: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Default request rate cap per second for user keys on generation\n"
            "endpoints (default: 0 = unlimited). Exceeding answers 429 + Retry-After.\n"
            "Per-key override: rate_per_sec."
        ),
    )
    default_rate_per_min: Optional[int] = Field(
        0,
        ge=0,
        description="Default request rate cap per minute for user keys (default: 0 = unlimited).",
    )
    default_rate_per_hour: Optional[int] = Field(
        0,
        ge=0,
        description="Default request rate cap per hour for user keys (default: 0 = unlimited).",
    )


class TtsProxyConfig(BaseConfigModel):
    """Authenticated proxy for an internal faster-qwen3-tts OpenAI-compatible
    TTS server (POST /v1/audio/speech). End users only ever talk to tabbyAPI;
    the upstream URL is internal and never exposed in responses or errors."""

    enable: Optional[bool] = Field(
        False,
        description=(
            "Enable the TTS proxy (default: False). Exposes POST /v1/audio/speech\n"
            "and GET /v1/audio/voices, forwarded to the internal faster-qwen3-tts\n"
            "server at base_url. Requires an API key with TTS access (user keys:\n"
            "allow_tts, granted via POST /v1/auth/keys/tts; legacy api/admin keys\n"
            "always have access). Per-key request rate limits apply."
        ),
    )
    base_url: Optional[str] = Field(
        "http://127.0.0.1:8000",
        description=(
            "Internal base URL of the faster-qwen3-tts OpenAI-compatible server\n"
            "(default: http://127.0.0.1:8000). Never shown to end users: redirects\n"
            "are not followed and upstream errors are sanitized."
        ),
    )
    api_key: Optional[str] = Field(
        None,
        description=(
            "API key sent to the upstream TTS server as 'Authorization: Bearer <key>'\n"
            "(default: None = no auth header). Set this when the upstream requires\n"
            "an API key (e.g. faster-qwen3-tts openai_server.py --api-key /\n"
            "QWEN_TTS_API_KEY). Never exposed to end users in responses or errors;\n"
            "the client's own tabbyAPI key is never forwarded upstream."
        ),
    )
    default_voice: Optional[str] = Field(
        "sohee",
        description=(
            "Voice used when a request omits 'voice' (default: sohee — warm Korean\n"
            "female voice, Qwen3-TTS CustomVoice). Any voice the upstream server\n"
            "knows can be requested explicitly; unknown voices fall back to the\n"
            "upstream's own default."
        ),
    )
    default_model: Optional[str] = Field(
        "tts-1",
        description="Model name sent upstream when a request omits 'model' (default: tts-1).",
    )
    voices: Optional[List[str]] = Field(
        default=[
            "sohee", "serena", "vivian", "uncle_fu", "dylan",
            "eric", "ryan", "aiden", "ono_anna",
        ],
        description=(
            "Voice IDs advertised by GET /v1/audio/voices (default: the nine\n"
            "Qwen3-TTS CustomVoice speakers). Informational for clients — requests\n"
            "are not restricted to this list; set it to the voices your upstream\n"
            "server actually has configured (e.g. voices.json clone names)."
        ),
    )
    timeout: Optional[int] = Field(
        300,
        ge=1,
        description="Upstream request timeout in seconds (default: 300).",
    )
    max_input_chars: Optional[int] = Field(
        0,
        ge=0,
        description=(
            "Global cap on speech input text length in characters (default: 0 =\n"
            "unlimited). Longer inputs are rejected with 400 before reaching the\n"
            "upstream. Per-key request rate limits apply on top."
        ),
    )


class ComfyuiProxyConfig(BaseConfigModel):
    """Authenticated proxy for an internal ComfyUI server. Exposes the ComfyUI
    workflow API under /v1/comfyui/* with per-key ownership isolation: a user
    key only sees its own prompts, history entries, queue items and output
    files. Destructive/admin endpoints (/free, /interrupt, queue/history
    clears, userdata) are never proxied. The upstream URL is never exposed."""

    enable: Optional[bool] = Field(
        False,
        description=(
            "Enable the ComfyUI proxy (default: False). Requires an API key with\n"
            "ComfyUI access (user keys: allow_comfyui, granted via\n"
            "POST /v1/auth/keys/comfyui; legacy api/admin keys always have access\n"
            "and see all prompts/outputs). Per-key request rate limits apply."
        ),
    )
    base_url: Optional[str] = Field(
        "http://127.0.0.1:8188",
        description=(
            "Internal base URL of the ComfyUI server (default: http://127.0.0.1:8188).\n"
            "Never shown to end users: redirects are not followed and upstream\n"
            "errors are sanitized."
        ),
    )
    timeout: Optional[int] = Field(
        600,
        ge=1,
        description=(
            "Upstream request timeout in seconds (default: 600). Workflow queueing\n"
            "and image generation can take a while; /view and /history polling are\n"
            "fast regardless."
        ),
    )


class McpConfig(BaseConfigModel):
    """MCP bridge for the built-in chat's assistant mode. Users register their
    own remote MCP servers (Streamable HTTP or legacy HTTP+SSE) in the browser;
    tabbyAPI speaks the MCP protocol on their behalf (browsers cannot call
    arbitrary MCP servers directly — CORS). Server URLs/credentials live in the
    browser and ride each request; tabbyAPI stores nothing persistent. Per-key
    feature gates and rate limits apply, like the service proxies."""

    enable: Optional[bool] = Field(
        True,
        description=(
            "Enable the MCP bridge (default: True). Exposes /v1/web/mcp/* for the\n"
            "chat assistant's tool loop. Requires an API key with MCP access (user\n"
            "keys: allow_mcp, granted via POST /v1/auth/keys/mcp; legacy api/admin\n"
            "keys always have access). Per-key request rate limits apply."
        ),
    )
    timeout: Optional[int] = Field(
        120,
        ge=1,
        description=(
            "Upstream MCP request timeout in seconds (default: 120). Tool calls\n"
            "can run long (shell commands, builds); list/status calls are fast."
        ),
    )
    max_servers_per_key: Optional[int] = Field(
        10,
        ge=1,
        description=(
            "Maximum distinct MCP server URLs one API key may keep live sessions\n"
            "to (default: 10). Oldest idle sessions are evicted beyond the cap."
        ),
    )
    session_idle: Optional[int] = Field(
        600,
        ge=30,
        description=(
            "Seconds an MCP session may sit idle before it is dropped and\n"
            "re-initialized on next use (default: 600)."
        ),
    )
    allowed_urls: Optional[List[str]] = Field(
        default_factory=list,
        description=(
            "Global MCP URL allowlist (default: empty = unrestricted). When\n"
            "non-empty, DEFAULT-DENY: every MCP server URL (including the legacy\n"
            "SSE endpoint event and every POST target) must match an entry or the\n"
            "bridge refuses it with 403 before connecting. Binds ALL keys,\n"
            "including legacy api/admin keys and disable_auth servers. Entries:\n"
            "exact URL (http://host:port/path, query/fragment ignored), origin\n"
            "(http://host:port, any path), hostname (any port, http/https), IP\n"
            "literal, or CIDR (v4/v6). Hostname URLs against IP/CIDR entries must\n"
            "resolve entirely inside the listed ranges. Per-key narrowing\n"
            "(UserKey.mcp_allowed_urls) intersects with this list. Changing it\n"
            "requires a restart, like all config."
        ),
    )

    @field_validator("allowed_urls")
    @classmethod
    def _validate_allowed_urls(cls, v):
        if not v:
            return v
        from common.mcp_client import parse_allowlist_entry

        for entry in v:
            try:
                parse_allowlist_entry(entry)
            except ValueError as e:
                raise ValueError(f"mcp.allowed_urls: {e}") from None
        return v


class ProxyConfig(BaseConfigModel):
    """Authenticated proxies for internal generation services (TTS, ComfyUI).
    End users always connect through tabbyAPI with their API key; the proxied
    services stay internal. Per-key feature gates and rate limits apply."""

    tts: Optional[TtsProxyConfig] = Field(
        default_factory=TtsProxyConfig,
    )
    comfyui: Optional[ComfyuiProxyConfig] = Field(
        default_factory=ComfyuiProxyConfig,
    )


class NotificationsConfig(BaseConfigModel):
    """Opt-in push notifications via ntfy (https://ntfy.sh). On configured events
    the server fires a non-blocking POST to an ntfy topic; subscribe to that topic
    with the ntfy Android/iOS app to get native push (e.g. new API-key registration
    requests awaiting approval). Self-host ntfy or use ntfy.sh. Default off; a
    failed send is logged and never affects the triggering request."""

    enable: Optional[bool] = Field(
        False,
        description="Enable ntfy push notifications (default: False).",
    )
    url: Optional[str] = Field(
        "https://ntfy.sh",
        description=(
            "ntfy server base URL (default: https://ntfy.sh). Point this at your\n"
            "self-hosted ntfy instance to keep events private."
        ),
    )
    topic: Optional[str] = Field(
        None,
        description=(
            "ntfy topic to publish to (required when enabled). Treat it as a\n"
            "secret on a public server, or set token. Subscribe to it in the\n"
            "ntfy app to receive notifications."
        ),
    )
    token: Optional[str] = Field(
        None,
        description=(
            "Optional ntfy access token (tk_...), sent as 'Authorization: Bearer\n"
            "<token>' (default: None). Use with a protected topic / self-hosted\n"
            "access control. Takes precedence over username/password."
        ),
    )
    username: Optional[str] = Field(
        None,
        description=(
            "Optional ntfy username for Basic auth (default: None). Used only when\n"
            "token is unset; sent as 'Authorization: Basic base64(user:password)'\n"
            "for self-hosted ntfy with user/password access control."
        ),
    )
    password: Optional[str] = Field(
        None,
        description="Optional ntfy password for Basic auth (paired with username).",
    )
    priority: Optional[int] = Field(
        3,
        description="ntfy message priority 1 (min) .. 5 (max) (default: 3).",
    )
    events: Optional[List[str]] = Field(
        default_factory=lambda: ["registration", "key_add", "key_remove", "key_ban"],
        description=(
            "Which events notify (default: registration, key_add, key_remove,\n"
            "key_ban). 'registration' = a new API-key request awaiting approval;\n"
            "key_* = admin key add/remove/ban. Empty list = all implemented events."
        ),
    )
    click_url: Optional[str] = Field(
        None,
        description=(
            "Optional URL opened when the notification is tapped (default: None),\n"
            "e.g. https://your-host/admin to jump straight to approvals."
        ),
    )


class TabbyConfigModel(BaseModel):
    """Base model for a TabbyConfig."""

    config: Optional[ConfigOverrideConfig] = Field(
        default_factory=ConfigOverrideConfig.model_construct,
    )
    network: Optional[NetworkConfig] = Field(
        default_factory=NetworkConfig.model_construct,
    )
    logging: Optional[LoggingConfig] = Field(
        default_factory=LoggingConfig.model_construct,
    )
    model: Optional[ModelConfig] = Field(
        default_factory=ModelConfig.model_construct,
    )
    draft_model: Optional[DraftModelConfig] = Field(
        default_factory=DraftModelConfig.model_construct,
    )
    lora: Optional[LoraConfig] = Field(
        default_factory=LoraConfig.model_construct,
    )
    embeddings: Optional[EmbeddingsConfig] = Field(
        default_factory=EmbeddingsConfig.model_construct,
    )
    rerank: Optional[RerankConfig] = Field(
        default_factory=RerankConfig.model_construct,
    )
    vision: Optional[VisionConfig] = Field(
        default_factory=VisionConfig.model_construct,
    )
    sampling: Optional[SamplingConfig] = Field(
        default_factory=SamplingConfig.model_construct,
    )
    memory: Optional[MemoryConfig] = Field(
        default_factory=MemoryConfig.model_construct,
    )
    developer: Optional[DeveloperConfig] = Field(
        default_factory=DeveloperConfig.model_construct,
    )
    beavernet: Optional[BeavernetConfig] = Field(
        default_factory=BeavernetConfig.model_construct,
    )
    web: Optional[WebConfig] = Field(
        default_factory=WebConfig.model_construct,
    )
    limits: Optional[KeyLimitsConfig] = Field(
        default_factory=KeyLimitsConfig.model_construct,
    )
    proxy: Optional[ProxyConfig] = Field(
        default_factory=ProxyConfig.model_construct,
    )
    mcp: Optional[McpConfig] = Field(
        default_factory=McpConfig.model_construct,
    )
    notifications: Optional[NotificationsConfig] = Field(
        default_factory=NotificationsConfig.model_construct,
    )

    model_config = ConfigDict(validate_assignment=True, protected_namespaces=())
