"""Community model-switch votes + on-the-fly switch executor (no GPU/server).

common.model is stubbed in sys.modules so the suite runs without torch; the
real load/unload path is exercised live on the rig.

Usage: cd tabbyAPI-Fork && python tests/test_model_vote.py
"""

import asyncio
import json
import os
import pathlib
import sys
import tempfile
import time
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import common.auth as auth
import common.key_usage as ku
from common.auth import AuthKeys, UserKey
from common.tabby_config import config

# Stub common.model BEFORE importing model_vote (its functions import it lazily).
_stub_model = types.ModuleType("common.model")
_stub_model.container = None


async def _stub_unload(**kwargs):
    _stub_model.container = None


async def _stub_load_gen(path, **kwargs):
    yield 1, 1, "model"


_stub_model.unload_model = _stub_unload
_stub_model.load_model_gen = _stub_load_gen
sys.modules["common.model"] = _stub_model

import common.model_vote as mv


def _kid(key):
    return ku.key_id(key)


class _FakeContainer:
    def __init__(self, name):
        self.model_dir = pathlib.Path(name)
        self.wait_calls = 0
        self.hang = False

    async def wait_for_jobs(self):
        self.wait_calls += 1
        if self.hang:
            await asyncio.sleep(3600)


class VoteTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)

        self._old_keys = auth.AUTH_KEYS
        self._old_disable = auth.DISABLE_AUTH
        auth.DISABLE_AUTH = False
        auth.AUTH_KEYS = AuthKeys(
            api_key="legacy-api", admin_key="legacy-admin",
            user_keys=[
                UserKey(key="k-alice", user="alice"),
                UserKey(key="k-bob", user="bob"),
                UserKey(key="k-carol", user="carol"),
                UserKey(key="k-dave", user="dave"),
                UserKey(key="k-erin", user="erin"),
            ],
        )
        ku._usage.clear()
        ku._loaded = True
        ku._dirty = False

        # Fresh models dir with two votable models + aux/noise dirs.
        self.models = pathlib.Path(self.tmp.name) / "models"
        for name, mtype in [("model-a", "gemma4"), ("model-b", "gemma4"),
                            ("emb-dir", "embedding_gemma2"), ("rerank-dir", "deberta-v2")]:
            d = self.models / name
            d.mkdir(parents=True)
            (d / "config.json").write_text(json.dumps({"model_type": mtype}))
        # model-b is admin-prepared (community proposals require a config).
        (self.models / "model-b" / "tabby_config.yml").write_text("model:\n  cache_size: 16384\n")
        (self.models / "no-config").mkdir()
        draft = self.models / "draft-dir"
        draft.mkdir()
        (draft / "config.json").write_text(json.dumps({"model_type": "gemma4"}))

        self._old_model_dir = config.model.model_dir
        self._old_draft = (config.draft_model.draft_model_dir, config.draft_model.draft_model_name)
        config.model.model_dir = str(self.models)
        config.draft_model.draft_model_dir = str(self.models)
        config.draft_model.draft_model_name = "draft-dir"
        config.web.vote_enable = True
        config.web.vote_active_window = 600
        config.web.vote_duration = 300
        config.web.vote_cooldown = 3600

        # Reset module state.
        mv._proposal = None
        mv._last_result = None
        mv._switch = None
        mv._cooldown.clear()
        mv._last_model_name = None
        mv._models_cache.update(ts=0.0, names=None, configured=None)
        _stub_model.container = _FakeContainer("model-a")

        # Record switch starts instead of running real tasks.
        self.switch_calls = []
        self._old_start = mv._start_switch
        mv._start_switch = lambda target, cap, kind: self.switch_calls.append((target, cap, kind))

    def tearDown(self):
        mv._start_switch = self._old_start
        mv._proposal = None
        mv._last_result = None
        mv._switch = None
        mv._cooldown.clear()
        mv._last_model_name = None
        mv._models_cache.update(ts=0.0, names=None, configured=None)
        _stub_model.container = None
        config.model.model_dir = self._old_model_dir
        config.draft_model.draft_model_dir, config.draft_model.draft_model_name = self._old_draft
        auth.AUTH_KEYS = self._old_keys
        auth.DISABLE_AUTH = self._old_disable
        ku._usage.clear()
        ku._dirty = False
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    def active(self, *keys):
        for k in keys:
            ku.record(k)


class TestVoting(VoteTestBase):
    def test_alone_instant_win(self):
        self.active("k-alice")
        st = mv.propose(_kid("k-alice"), "model-b")
        self.assertIsNone(st["proposal"])
        self.assertEqual(self.switch_calls, [("model-b", mv.VOTE_DRAIN_CAP_S, "won")])
        self.assertEqual(mv._last_result["kind"], "won")
        self.assertGreater(mv._cooldown[_kid("k-alice")], 0)

    def test_majority_of_three(self):
        self.active("k-alice", "k-bob", "k-carol")
        st = mv.propose(_kid("k-alice"), "model-b")
        self.assertEqual(st["proposal"]["needed"], 2)
        self.assertEqual(st["proposal"]["yes"], 1)  # proposer auto-yes
        self.assertEqual(st["you"]["eligible"], True)
        st = mv.cast(_kid("k-bob"), True)
        self.assertIsNone(st["proposal"])
        self.assertEqual(self.switch_calls, [("model-b", mv.VOTE_DRAIN_CAP_S, "won")])

    def test_two_active_need_both(self):
        self.active("k-alice", "k-bob")
        mv.propose(_kid("k-alice"), "model-b")
        self.assertEqual(mv._proposal["needed"], 2)
        st = mv.cast(_kid("k-bob"), False)
        self.assertIsNone(st["proposal"])
        self.assertEqual(mv._last_result["kind"], "rejected")
        self.assertEqual(self.switch_calls, [])

    def test_four_active_need_three_early_reject(self):
        self.active("k-alice", "k-bob", "k-carol", "k-dave")
        mv.propose(_kid("k-alice"), "model-b")
        self.assertEqual(mv._proposal["needed"], 3)
        mv.cast(_kid("k-bob"), True)
        st = mv.cast(_kid("k-carol"), False)
        self.assertIsNotNone(st["proposal"])  # 2 yes + 1 undecided = 3, still reachable
        st = mv.cast(_kid("k-dave"), False)
        self.assertIsNone(st["proposal"])
        self.assertEqual(mv._last_result["kind"], "rejected")

    def test_non_voter_cannot_vote(self):
        self.active("k-alice", "k-bob")
        mv.propose(_kid("k-alice"), "model-b")
        ku.record("k-erin")  # active NOW but not in the snapshot
        with self.assertRaises(mv.VoteError) as ctx:
            mv.cast(_kid("k-erin"), True)
        self.assertEqual(ctx.exception.status, 403)

    def test_cooldown_and_admin_bypass(self):
        self.active("k-alice", "k-bob")
        mv.propose(_kid("k-alice"), "model-b")
        mv.admin_cancel()
        with self.assertRaises(mv.VoteError) as ctx:
            mv.propose(_kid("k-alice"), "model-b")
        self.assertEqual(ctx.exception.status, 429)
        # Admin key bypasses the cooldown.
        st = mv.propose(_kid("legacy-admin"), "model-b", is_admin=True)
        self.assertIsNotNone(st["proposal"])

    def test_expiry(self):
        self.active("k-alice", "k-bob")
        mv.propose(_kid("k-alice"), "model-b")
        mv._proposal["expires"] = time.time() - 1
        st = mv.state()
        self.assertIsNone(st["proposal"])
        self.assertEqual(st["last_result"]["kind"], "expired")
        self.assertEqual(self.switch_calls, [])

    def test_unknown_and_current_model(self):
        self.active("k-alice")
        with self.assertRaises(mv.VoteError) as ctx:
            mv.propose(_kid("k-alice"), "nope")
        self.assertEqual(ctx.exception.status, 404)
        with self.assertRaises(mv.VoteError) as ctx:
            mv.propose(_kid("k-alice"), "model-a")
        self.assertEqual(ctx.exception.status, 400)

    def test_busy_conflicts(self):
        self.active("k-alice", "k-bob")
        mv.propose(_kid("k-alice"), "model-b")
        with self.assertRaises(mv.VoteError) as ctx:
            mv.propose(_kid("k-bob"), "model-b")
        self.assertEqual(ctx.exception.status, 409)
        mv.admin_cancel()
        mv._switch = {"phase": "loading", "target": "model-b", "loaded": 0, "total": 0}
        with self.assertRaises(mv.VoteError) as ctx:
            mv.propose(_kid("k-alice"), "model-b")
        self.assertEqual(ctx.exception.status, 409)
        with self.assertRaises(mv.VoteError) as ctx:
            mv.admin_switch("model-b")
        self.assertEqual(ctx.exception.status, 409)

    def test_admin_switch_cancels_vote(self):
        self.active("k-alice", "k-bob")
        mv.propose(_kid("k-alice"), "model-b")
        st = mv.admin_switch("model-b")
        self.assertIsNone(st["proposal"])
        self.assertEqual(mv._last_result["kind"], "cancelled")
        self.assertEqual(self.switch_calls, [("model-b", 0.0, "admin")])

    def test_admin_cancel(self):
        self.active("k-alice", "k-bob")
        mv.propose(_kid("k-alice"), "model-b")
        st = mv.admin_cancel()
        self.assertIsNone(st["proposal"])
        self.assertEqual(st["last_result"]["kind"], "cancelled")
        with self.assertRaises(mv.VoteError):
            mv.admin_cancel()

    def test_disabled(self):
        config.web.vote_enable = False
        self.active("k-alice")
        with self.assertRaises(mv.VoteError) as ctx:
            mv.propose(_kid("k-alice"), "model-b")
        self.assertEqual(ctx.exception.status, 403)

    def test_votable_models_filter(self):
        names = mv.votable_models()
        self.assertEqual(names, ["model-a", "model-b"])

    def test_state_you_section(self):
        self.active("k-alice", "k-bob", "k-carol")
        mv.propose(_kid("k-alice"), "model-b")
        st = mv.state(_kid("k-bob"))
        self.assertTrue(st["you"]["eligible"])
        self.assertFalse(st["you"]["voted"])
        self.assertEqual(st["you"]["cooldown_remaining"], 0)
        mv.cast(_kid("k-bob"), False)  # 1 yes + 1 undecided of 3 -> still open
        st = mv.state(_kid("k-alice"))
        self.assertTrue(st["you"]["voted"])
        self.assertGreater(st["you"]["cooldown_remaining"], 3500)
        anon = mv.state()
        self.assertIsNone(anon["you"])
        self.assertIn("model-b", anon["models"])
        self.assertEqual(anon["current_model"], "model-a")

    def test_active_window(self):
        ku.record("k-alice")
        ku._usage[_kid("k-bob")] = {"first": 0, "last": time.time() - 700, "count": 1}
        act = ku.active_key_ids(600)
        self.assertIn(_kid("k-alice"), act)
        self.assertNotIn(_kid("k-bob"), act)


class TestPerModelConfig(VoteTestBase):
    def test_state_configured_list(self):
        st = mv.state()
        self.assertEqual(st["configured"], ["model-b"])
        self.assertIn("model-a", st["models"])  # unconfigured still listed (admin)

    def test_unconfigured_blocked_for_community(self):
        (self.models / "model-b" / "tabby_config.yml").unlink()
        mv.invalidate_models_cache()
        self.active("k-alice")
        with self.assertRaises(mv.VoteError) as ctx:
            mv.propose(_kid("k-alice"), "model-b")
        self.assertEqual(ctx.exception.status, 403)
        # Admin propose + admin switch are NOT blocked.
        st = mv.propose(_kid("legacy-admin"), "model-b", is_admin=True)
        self.assertIsNotNone(st["proposal"])
        mv.admin_cancel()
        mv.admin_switch("model-b")
        self.assertEqual(self.switch_calls, [("model-b", 0.0, "admin")])

    def test_switch_kwargs_baseline_plus_override(self):
        old = (config.model.cache_size, config.model.gpu_split, config.model.tensor_parallel)
        try:
            config.model.cache_size = 32768
            config.model.gpu_split = [22, 22, 22, 22]
            config.model.tensor_parallel = True
            (self.models / "model-b" / "tabby_config.yml").write_text(
                "model:\n  cache_size: 8192\n  gpu_split: [20, 20]\n")
            kw = mv.switch_kwargs("model-b")
            self.assertEqual(kw["cache_size"], 8192)          # override wins
            self.assertEqual(kw["gpu_split"], [20, 20])       # override wins
            self.assertTrue(kw["tensor_parallel"])            # baseline inherited
            self.assertIn("draft_model", kw)                  # baseline draft section
            # Unconfigured model -> pure baseline.
            kw_a = mv.switch_kwargs("model-a")
            self.assertEqual(kw_a["cache_size"], 32768)
            self.assertEqual(kw_a["gpu_split"], [22, 22, 22, 22])
        finally:
            config.model.cache_size, config.model.gpu_split, config.model.tensor_parallel = old

    def test_switch_kwargs_draft_disable_nulls(self):
        (self.models / "model-b" / "tabby_config.yml").write_text(
            "draft_model:\n  draft_mode: null\n  draft_model_name: null\n")
        kw = mv.switch_kwargs("model-b")
        self.assertIsNone(kw["draft_model"]["draft_model_name"])
        self.assertIsNone(kw["draft_model"]["draft_mode"])

    def test_save_validate_remove(self):
        st = mv.save_model_config("model-b", "model:\n  cache_size: 4096\n")
        self.assertIn("model-b", st["configured"])
        self.assertEqual((self.models / "model-b" / "tabby_config.yml").read_text(),
                         "model:\n  cache_size: 4096\n")
        for bad, status in [
            ("model: [unclosed", 400),                       # invalid YAML
            ("- a\n- b\n", 400),                             # not a mapping
            ("network:\n  host: 0.0.0.0\n", 400),            # foreign top-level key
            ("model: scalar\n", 400),                        # section not a mapping
        ]:
            with self.assertRaises(mv.VoteError) as ctx:
                mv.save_model_config("model-b", bad)
            self.assertEqual(ctx.exception.status, status)
        with self.assertRaises(mv.VoteError) as ctx:
            mv.save_model_config("nope", "model:\n  cache_size: 1\n")
        self.assertEqual(ctx.exception.status, 404)
        with self.assertRaises(mv.VoteError) as ctx:
            mv.save_model_config("../escape", "model:\n  cache_size: 1\n")
        self.assertEqual(ctx.exception.status, 404)
        # Empty text removes the file + blocks community proposals again.
        st = mv.save_model_config("model-b", "  \n")
        self.assertNotIn("model-b", st["configured"])
        self.assertFalse((self.models / "model-b" / "tabby_config.yml").exists())

    def test_config_info_and_baseline(self):
        from ruamel.yaml import YAML
        info = mv.model_config_info("model-b")
        self.assertTrue(info["exists"])
        self.assertIn("cache_size: 16384", info["yaml"])
        self.assertIn("model:", info["baseline_yaml"])
        baseline = YAML(typ="safe").load(info["baseline_yaml"])
        self.assertNotIn("model_dir", baseline["model"])
        self.assertNotIn("model_name", baseline["model"])
        self.assertIn("cache_size", info["summary"])
        info_a = mv.model_config_info("model-a")
        self.assertFalse(info_a["exists"])
        self.assertEqual(info_a["yaml"], "")

    def test_unreadable_config_falls_back_to_baseline(self):
        (self.models / "model-b" / "tabby_config.yml").write_text("model: [broken")
        kw = mv.switch_kwargs("model-b")  # must not raise
        self.assertIn("draft_model", kw)
        self.assertTrue(mv.has_custom_config("model-b"))  # file exists -> votable


class TestSwitchExecutor(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.models = pathlib.Path(self.tmp.name) / "models"
        for name in ("model-a", "model-b"):
            (self.models / name).mkdir(parents=True)
        self._old_model_dir = config.model.model_dir
        config.model.model_dir = str(self.models)
        mv._proposal = None
        mv._last_result = None
        mv._switch = None
        mv._last_model_name = None
        self.loads = []
        self.load_kwargs = []
        self.unloads = []

        async def fake_unload(**kwargs):
            self.unloads.append(kwargs)
            _stub_model.container = None

        async def fake_load_gen(path, **kwargs):
            self.loads.append(pathlib.Path(path).name)
            self.load_kwargs.append(kwargs)
            if pathlib.Path(path).name == "bad-model":
                raise RuntimeError("OOM")
            yield 1, 2, "model"
            yield 2, 2, "model"

        self._old_unload = _stub_model.unload_model
        self._old_load = _stub_model.load_model_gen
        _stub_model.unload_model = fake_unload
        _stub_model.load_model_gen = fake_load_gen
        _stub_model.container = _FakeContainer("model-a")

    def tearDown(self):
        _stub_model.unload_model = self._old_unload
        _stub_model.load_model_gen = self._old_load
        _stub_model.container = None
        mv._switch = None
        mv._last_result = None
        mv._last_model_name = None
        config.model.model_dir = self._old_model_dir
        os.chdir(self._old_cwd)
        self.tmp.cleanup()

    async def test_success(self):
        mv._switch = {"phase": "draining", "target": "model-b", "loaded": 0, "total": 0, "started": 0}
        await mv._run_switch("model-b", 60.0, "won")
        self.assertEqual(self.loads, ["model-b"])
        self.assertEqual(self.unloads, [{"skip_wait": True}])
        self.assertIsNone(mv._switch)
        self.assertEqual(mv._last_result["kind"], "won")
        self.assertEqual(mv._last_model_name, "model-b")

    async def test_switch_passes_baseline_and_override_kwargs(self):
        old = config.model.cache_size
        try:
            config.model.cache_size = 32768
            (self.models / "model-b" / "tabby_config.yml").write_text("model:\n  cache_size: 8192\n")
            mv._switch = {"phase": "draining", "target": "model-b", "loaded": 0, "total": 0, "started": 0}
            await mv._run_switch("model-b", 60.0, "won")
            self.assertEqual(self.load_kwargs[0]["cache_size"], 8192)
            self.assertIn("draft_model", self.load_kwargs[0])
        finally:
            config.model.cache_size = old

    async def test_failure_rolls_back(self):
        mv._switch = {"phase": "draining", "target": "bad-model", "loaded": 0, "total": 0, "started": 0}
        await mv._run_switch("bad-model", 60.0, "won")
        self.assertEqual(self.loads, ["bad-model", "model-a"])
        self.assertIsNone(mv._switch)
        self.assertEqual(mv._last_result["kind"], "failed")
        self.assertTrue(mv._last_result["rolled_back"])
        self.assertEqual(mv._last_model_name, "model-a")
        # Rollback loads the OLD model with its own baseline+override kwargs.
        self.assertIn("draft_model", self.load_kwargs[1])

    async def test_drain_cap_aborts_stragglers(self):
        _stub_model.container.hang = True
        mv._switch = {"phase": "draining", "target": "model-b", "loaded": 0, "total": 0, "started": 0}
        await mv._run_switch("model-b", 0.05, "admin")
        self.assertEqual(self.unloads, [{"skip_wait": True}])
        self.assertEqual(mv._last_result["kind"], "admin")

    async def test_no_container_loads_directly(self):
        _stub_model.container = None
        mv._switch = {"phase": "draining", "target": "model-b", "loaded": 0, "total": 0, "started": 0}
        await mv._run_switch("model-b", 60.0, "admin")
        self.assertEqual(self.loads, ["model-b"])
        self.assertEqual(self.unloads, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)