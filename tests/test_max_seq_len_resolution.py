"""CPU tests for max_seq_len / cache_size resolution at load (paged mode).

Regression: config.prepare() leaves config.max_seq_len at the checkpoint's
max_position_embeddings. The paged load branch used to call adjust_cache_size()
BEFORE applying the configured max_seq_len, so the "larger than the cache size"
warning reported the MODEL's limit (e.g. 1048576) instead of the value in
config.yml (e.g. 128000) -- and the CFG heuristic fired off that stale value too.

Run on a box with the backend deps installed (rig):
    python tests/test_max_seq_len_resolution.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Prime the module graph the way the app does: entering the backend container
# first hits a base_model_container <-> common.model circular import.
import common.model  # noqa: F401
from backends.exllamav2 import model as m

MODEL_MAX = 1048576  # Muse-Glimmer text_config.max_position_embeddings


class _Recorder:
    def __init__(self):
        self.msgs = []

    def warning(self, msg, *a, **k):
        self.msgs.append(str(msg))

    def info(self, msg, *a, **k):
        pass

    def debug(self, msg, *a, **k):
        pass

    def error(self, msg, *a, **k):
        self.msgs.append(str(msg))


def resolve(user_max_seq_len, user_cache_size, model_max=MODEL_MAX):
    """Run the paged load branch's resolution order against the REAL methods."""
    rec = _Recorder()
    old = m.xlogger
    m.xlogger = rec
    try:
        c = types.SimpleNamespace()
        c.config = types.SimpleNamespace(max_seq_len=model_max)
        c.hf_model = types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                get_max_position_embeddings=lambda: model_max))
        c.cache_size = 0

        cs = user_cache_size
        if cs is None:
            cs = user_max_seq_len if user_max_seq_len is not None else 4096
        if user_max_seq_len:
            c.config.max_seq_len = user_max_seq_len
        c.cache_size = m.ExllamaV2Container.adjust_cache_size(c, cs)
        c.config.max_seq_len = m.ExllamaV2Container.adjust_max_seq_len(c, user_max_seq_len)
        return c.config.max_seq_len, c.cache_size, rec.msgs
    finally:
        m.xlogger = old


def main():
    fails = []

    def check(name, cond, extra=""):
        print(("PASS " if cond else "FAIL ") + name + (("  " + extra) if extra else ""))
        if not cond:
            fails.append(name)

    # 1. The reported case: config.yml max_seq_len 128000, cache_size 512000.
    # Fits comfortably -> no warning at all, and the configured value survives.
    seq, cache, msgs = resolve(128000, 512000)
    check("configured max_seq_len kept", seq == 128000, f"seq={seq}")
    check("cache_size kept", cache == 512000, f"cache={cache}")
    check("no spurious max_seq_len warning", not msgs, f"msgs={msgs}")

    # 2. A genuine over-limit request warns ONCE, naming the CONFIGURED value.
    seq, cache, msgs = resolve(1048576, 512000)
    limit = [w for w in msgs if "larger than the cache size" in w]
    check("over-limit clamped to cache", seq == 512000, f"seq={seq}")
    check("over-limit warns exactly once", len(limit) == 1, f"msgs={msgs}")
    check("warning names the configured value",
          bool(limit) and "1048576" in limit[0] and "512000" in limit[0])

    # 3. max_seq_len unset -> resolved from min(model limit, cache), and the
    # model limit must NOT be reported as a user-set value.
    seq, cache, msgs = resolve(None, 512000)
    check("unset max_seq_len resolves to cache", seq == 512000, f"seq={seq}")
    check("unset: no 'larger than the cache size' warning",
          not [w for w in msgs if "larger than the cache size" in w], f"msgs={msgs}")
    check("unset: reports the override",
          any("max_seq_len is undefined" in w for w in msgs))

    # 4. cache_size unset -> defaults to max_seq_len (no clamp, no warning).
    seq, cache, msgs = resolve(128000, None)
    check("cache defaults to max_seq_len", cache == 128000 and seq == 128000,
          f"seq={seq} cache={cache}")
    check("cache default: no max_seq_len warning",
          not [w for w in msgs if "larger than the cache size" in w])

    # 5. The CFG heuristic must use the CONFIGURED value, not the model limit:
    # 512000 >= 2 * 128000 -> no CFG warning (it used to fire off 1048576).
    _, _, msgs = resolve(128000, 512000)
    check("no spurious CFG warning", not [w for w in msgs if "CFG" in w])

    # 6. cache_size rounding is unchanged.
    seq, cache, msgs = resolve(4096, 5000)
    check("cache rounded up to a multiple of 256", cache == 5120, f"cache={cache}")
    check("rounding warns", any("not a multiple of 256" in w for w in msgs))

    print()
    if fails:
        print(f"{len(fails)} FAILED: {fails}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
