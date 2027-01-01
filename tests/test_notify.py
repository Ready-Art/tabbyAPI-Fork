"""ntfy notification client (common/notify.py) — no GPU/server needed.

Spins up a mock ntfy HTTP server and verifies: disabled => no send; enabled =>
POST to /<topic> with Title/Priority/Tags/Click headers + body; event filtering;
token auth header. Run: cd tabbyAPI-Fork && python tests/test_notify.py
"""
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.config_models import NotificationsConfig
from common.tabby_config import config
from common.notify import notify


class _Handler(BaseHTTPRequestHandler):
    received = []

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")
        _Handler.received.append(
            {"path": self.path, "headers": dict(self.headers), "body": body}
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


class TestNotify(unittest.TestCase):
    def setUp(self):
        _Handler.received = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self._old = config.notifications

    def tearDown(self):
        config.notifications = self._old
        self.server.shutdown()
        self.server.server_close()

    def _url(self):
        return f"http://127.0.0.1:{self.port}"

    def _wait(self, n=1, timeout=5.0):
        t0 = time.time()
        while len(_Handler.received) < n and time.time() - t0 < timeout:
            time.sleep(0.02)

    def test_disabled_no_send(self):
        config.notifications = NotificationsConfig(enable=False, topic="t", url=self._url())
        notify("registration", "T", "M")
        self._wait(1, 0.4)
        self.assertEqual(len(_Handler.received), 0)

    def test_no_topic_no_send(self):
        config.notifications = NotificationsConfig(enable=True, topic=None, url=self._url())
        notify("registration", "T", "M")
        self._wait(1, 0.4)
        self.assertEqual(len(_Handler.received), 0)

    def test_registration_send(self):
        config.notifications = NotificationsConfig(
            enable=True, topic="mytopic", url=self._url(), priority=4,
            click_url="https://x/admin",
        )
        notify("registration", "New reg", "User bob requested a key", tags=["key"])
        self._wait(1)
        self.assertEqual(len(_Handler.received), 1)
        r = _Handler.received[0]
        self.assertEqual(r["path"], "/mytopic")
        self.assertEqual(r["body"], "User bob requested a key")
        self.assertEqual(r["headers"].get("Title"), "New reg")
        self.assertEqual(r["headers"].get("Priority"), "4")
        self.assertEqual(r["headers"].get("Tags"), "key")
        self.assertEqual(r["headers"].get("Click"), "https://x/admin")

    def test_token_auth_header(self):
        config.notifications = NotificationsConfig(
            enable=True, topic="t", url=self._url(), token="tk_secret"
        )
        notify("registration", "T", "M")
        self._wait(1)
        self.assertEqual(_Handler.received[0]["headers"].get("Authorization"), "Bearer tk_secret")

    def test_basic_auth_header(self):
        import base64
        config.notifications = NotificationsConfig(
            enable=True, topic="t", url=self._url(), username="phil", password="secret"
        )
        notify("registration", "T", "M")
        self._wait(1)
        expect = "Basic " + base64.b64encode(b"phil:secret").decode("ascii")
        self.assertEqual(_Handler.received[0]["headers"].get("Authorization"), expect)

    def test_token_wins_over_basic(self):
        config.notifications = NotificationsConfig(
            enable=True, topic="t", url=self._url(), token="tk_tok",
            username="phil", password="secret"
        )
        notify("registration", "T", "M")
        self._wait(1)
        self.assertEqual(_Handler.received[0]["headers"].get("Authorization"), "Bearer tk_tok")

    def test_event_filter_excludes(self):
        config.notifications = NotificationsConfig(
            enable=True, topic="t", url=self._url(), events=["registration"]
        )
        notify("key_add", "T", "M")
        self._wait(1, 0.4)
        self.assertEqual(len(_Handler.received), 0)

    def test_empty_events_allows_all(self):
        config.notifications = NotificationsConfig(
            enable=True, topic="t", url=self._url(), events=[]
        )
        notify("key_ban", "T", "M")
        self._wait(1)
        self.assertEqual(len(_Handler.received), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
