"""
DEV hot-reload watcher: poll exllamav2/tabby Python sources and apply changed modules
onto the live model without a restart (developer.hot_reload). Weights/KV are preserved;
CUDA graphs recapture; TP workers sync. Method-level edits apply live; structural changes
(new ctor attributes, config/arch, C++/CUDA) still need a restart.
"""

import asyncio
import importlib
import pathlib
import sys

from common.logger import xlogger
from common.tabby_config import config


def _watch_roots():
    """(package_root, module_prefix) pairs for the exllamav2 fork + tabby backend/common.
    Prefer already-imported modules (the server loads them at startup); fall back to a
    fresh import for standalone use."""
    roots = []
    try:
        import exllamav2
        roots.append((pathlib.Path(exllamav2.__file__).parent, "exllamav2"))
    except Exception:
        pass
    for modname, prefix in (("backends.exllamav2", "backends.exllamav2"),
                            ("common", "common")):
        mod = sys.modules.get(modname)
        if mod is None:
            try:
                mod = importlib.import_module(modname)
            except Exception:
                mod = None
        if mod is None:
            continue
        # tabby's backends/ and common/ are namespace packages (no __init__.py):
        # __file__ is None, so fall back to the package __path__.
        f = getattr(mod, "__file__", None)
        if f:
            root = pathlib.Path(f).parent
        else:
            paths = list(getattr(mod, "__path__", []))
            root = pathlib.Path(paths[0]) if paths else None
        if root:
            roots.append((root, prefix))
    return roots


def _module_for(path: pathlib.Path, root: pathlib.Path, prefix: str):
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join([prefix] + parts) if parts else prefix


def _snapshot(roots):
    snap = {}
    for root, prefix in roots:
        for p in root.rglob("*.py"):
            try:
                snap[str(p)] = (p.stat().st_mtime, _module_for(p, root, prefix))
            except OSError:
                pass
    return snap


def _apply(changed_modules):
    from common import model as common_model

    container = common_model.container
    model = getattr(container, "model", None)
    drafter = getattr(container, "mtp_drafter", None)
    tp_group = getattr(container, "tp_group", None)

    exl2_mods = sorted(m for m in changed_modules if m == "exllamav2" or m.startswith("exllamav2."))
    tabby_mods = sorted(m for m in changed_modules if m not in exl2_mods)

    if exl2_mods:
        try:
            from exllamav2 import hot_reload
            hot_reload.apply_reload(model, drafter, tp_group, exl2_mods)
        except Exception as ex:
            xlogger.warning(f"Hot-reload (exllamav2) failed: {ex!r}")

    for name in tabby_mods:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        try:
            importlib.reload(mod)
            xlogger.info(f"Hot-reload: reloaded {name}")
        except Exception as ex:
            xlogger.warning(f"Hot-reload: failed to reload {name}: {ex!r}")

    # Re-bind the live container to its (possibly) reloaded class so backend method
    # edits apply without a restart. Instance state (model/drafter/cache) is preserved.
    if container is not None:
        cls = type(container)
        mod = sys.modules.get(cls.__module__)
        new_cls = getattr(mod, cls.__name__, None) if mod else None
        if new_cls is not None and new_cls is not cls:
            try:
                container.__class__ = new_cls
                xlogger.info(f"Hot-reload: re-bound container to {cls.__module__}.{cls.__name__}")
            except TypeError:
                pass


async def start_hot_reload():
    """Start the source-watcher task. Returns the asyncio.Task (or None on error)."""
    interval = config.developer.hot_reload_interval or 1.0
    roots = _watch_roots()
    if not roots:
        xlogger.warning("Hot-reload: no watchable package roots found; disabled")
        return None

    snap = _snapshot(roots)
    xlogger.info(f"Hot-reload ENABLED (dev): watching {len(snap)} sources across "
                 f"{len(roots)} package(s), poll {interval}s")

    async def _loop():
        nonlocal snap
        while True:
            await asyncio.sleep(interval)
            try:
                cur = _snapshot(roots)
                changed = []
                for path, (mtime, modname) in cur.items():
                    old = snap.get(path)
                    if old is None or old[0] != mtime:
                        changed.append(modname)
                snap = cur
                if changed:
                    # debounce: let a multi-file save settle, then reload the union of
                    # everything that changed across the settle window.
                    await asyncio.sleep(0.3)
                    cur2 = _snapshot(roots)
                    for path, (mtime, modname) in cur2.items():
                        old = snap.get(path)
                        if old is None or old[0] != mtime:
                            changed.append(modname)
                    snap = cur2
                    _apply(sorted(set(changed)))
            except asyncio.CancelledError:
                raise
            except Exception as ex:
                xlogger.warning(f"Hot-reload watcher error: {ex!r}")

    return asyncio.create_task(_loop())
