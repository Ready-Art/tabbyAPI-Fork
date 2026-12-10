"""Aggregated per-user embedding usage logging, no GPU/server.

Verifies: per-user aggregation, summary line format, anonymous bucket,
flush reset, interval=0 disables recording, periodic flusher task, and
the config default.

Usage: cd tabbyAPI-Fork && python tests/test_embedding_stats.py
"""

import asyncio
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from loguru import logger

import common.embedding_stats as stats
from common.tabby_config import config


def run(coro):
    return asyncio.run(coro)


class TestEmbeddingStats(unittest.TestCase):
    def setUp(self):
        self._old_interval = config.logging.log_embedding_summary_interval
        config.logging.log_embedding_summary_interval = 60
        stats._stats.clear()
        stats._window_start = None
        self.messages = []
        self._sink_id = logger.add(self.messages.append, level="INFO", format="{message}")

    def tearDown(self):
        config.logging.log_embedding_summary_interval = self._old_interval
        logger.remove(self._sink_id)
        stats._stats.clear()
        stats._window_start = None

    def test_default_interval_is_60(self):
        from common.config_models import LoggingConfig

        self.assertEqual(LoggingConfig().log_embedding_summary_interval, 60)
        self.assertFalse(LoggingConfig().log_http_access)

    def test_per_user_aggregation_and_format(self):
        stats.record_embedding_request("alice", 3, 300)
        stats.record_embedding_request("alice", 1, 100)
        stats.record_embedding_request("bob", 2, 50)
        self.assertTrue(stats.flush_embedding_stats())
        self.assertEqual(len(self.messages), 1)
        line = str(self.messages[0])
        self.assertTrue(line.startswith("Embeddings ("))
        self.assertIn("user=alice 2 reqs, 4 inputs, 400 tok", line)
        self.assertIn("user=bob 1 reqs, 2 inputs, 50 tok", line)
        # flush resets the window
        self.assertFalse(stats.flush_embedding_stats())
        self.assertEqual(len(self.messages), 1)

    def test_anonymous_bucket(self):
        stats.record_embedding_request(None, 1, 10)
        stats.flush_embedding_stats()
        self.assertIn("user=(anonymous) 1 reqs, 1 inputs, 10 tok", str(self.messages[0]))

    def test_no_activity_no_line(self):
        self.assertFalse(stats.flush_embedding_stats())
        self.assertEqual(self.messages, [])

    def test_interval_zero_disables_recording(self):
        config.logging.log_embedding_summary_interval = 0
        stats.record_embedding_request("alice", 1, 10)
        self.assertEqual(stats._stats, {})
        self.assertFalse(stats.flush_embedding_stats())

    def test_periodic_flusher(self):
        config.logging.log_embedding_summary_interval = 1

        async def go():
            task = stats.start_embedding_stats_flusher()
            stats.record_embedding_request("alice", 2, 20)
            await asyncio.sleep(1.3)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        run(go())
        self.assertEqual(len(self.messages), 1)
        self.assertIn("user=alice 1 reqs, 2 inputs, 20 tok", str(self.messages[0]))
        # window drained -> a second interval with no traffic logs nothing
        self.assertEqual(stats._stats, {})

    def test_flusher_reads_interval_live(self):
        config.logging.log_embedding_summary_interval = 0

        async def go():
            task = stats.start_embedding_stats_flusher()
            await asyncio.sleep(0.05)
            # disabled -> nothing recorded
            stats.record_embedding_request("alice", 1, 10)
            self.assertEqual(stats._stats, {})
            # hot-enabled -> recording resumes without a restart
            config.logging.log_embedding_summary_interval = 60
            stats.record_embedding_request("alice", 1, 10)
            self.assertIn("alice", stats._stats)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        run(go())


if __name__ == "__main__":
    unittest.main(verbosity=2)
