"""CPU-only: prompt/message/response content must never be written to logs.

Guards the privacy removal of:
  - logging.log_prompt / log_generation_params / log_requests /
    log_chat_completion_requests config options,
  - common/debug_requests.py (logs/debug/*.json request dumps),
  - common/networking.log_request (full request body dump),
  - DEBUG log_extra dumps of prompts/responses/raw request bodies in
    the OAI routers/utils and tool-call parsers.

No GPU, no model load. Run:
  venv/bin/python -m unittest tests.test_no_content_logging -v
"""

import pathlib
import unittest
from unittest import mock

from common import gen_logging
from common.config_models import LoggingConfig

ROOT = pathlib.Path(__file__).resolve().parent.parent
SENTINEL = "SECRET-USER-CHAT-CONTENT-12345"


class TestGenLoggingIsNoOp(unittest.TestCase):
    def test_log_prompt_emits_nothing(self):
        with mock.patch.object(gen_logging.xlogger, "info") as info, \
             mock.patch.object(gen_logging.xlogger, "debug") as debug:
            self.assertIsNone(gen_logging.log_prompt(SENTINEL, "req1", negative_prompt=SENTINEL))
        info.assert_not_called()
        debug.assert_not_called()

    def test_log_response_emits_nothing(self):
        with mock.patch.object(gen_logging.xlogger, "info") as info:
            self.assertIsNone(gen_logging.log_response("req1", SENTINEL))
        info.assert_not_called()

    def test_log_generation_params_emits_nothing(self):
        with mock.patch.object(gen_logging.xlogger, "info") as info:
            self.assertIsNone(gen_logging.log_generation_params(prompt=SENTINEL))
        info.assert_not_called()


class TestConfigHasNoContentLoggingOptions(unittest.TestCase):
    def test_removed_fields(self):
        fields = set(LoggingConfig.model_fields)
        for name in (
            "log_prompt",
            "log_generation_params",
            "log_requests",
            "log_chat_completion_requests",
        ):
            self.assertNotIn(name, fields)

    def test_metadata_summary_still_available(self):
        # Metadata-only summary is the only request logging that may stay.
        self.assertIn("log_request_summary", LoggingConfig.model_fields)


class TestRequestBodyNeverLogged(unittest.TestCase):
    def test_debug_requests_module_gone(self):
        self.assertFalse((ROOT / "common" / "debug_requests.py").exists())

    def test_global_depends_has_no_body_logger(self):
        from common.networking import get_global_depends

        depends = get_global_depends()
        self.assertEqual(len(depends), 1)
        self.assertNotIn("log_request", str(depends))

    def test_router_has_no_raw_body_dump(self):
        src = (ROOT / "endpoints" / "OAI" / "router.py").read_text()
        self.assertNotIn("debug_requests", src)
        self.assertNotIn("raw_json", src)
        self.assertNotIn('{"raw":', src)


class TestNoContentInDebugLogExtras(unittest.TestCase):
    def test_no_prompt_response_extras(self):
        offenders = []
        for rel in [
            "endpoints/OAI/utils/chat_completion.py",
            "endpoints/OAI/utils/completion.py",
            "endpoints/OAI/utils/toolcall_formats/mistral_old.py",
        ]:
            src = (ROOT / rel).read_text()
            for banned in ('"prompt":', '"prompts":', '"response":', '"raw_text":', '"raw_json":'):
                if banned in src:
                    offenders.append(f"{rel}: {banned}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
