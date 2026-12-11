"""Roleplay Chat page: route, security headers, asset presence, no external origins."""

import asyncio
import pathlib
import unittest

from endpoints.web import router as web_router

_STATIC = pathlib.Path(web_router.__file__).parent / "static"


class TestChatPage(unittest.TestCase):
    def test_chat_route_serves_html(self):
        resp = asyncio.run(web_router.chat_page())
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(str(resp.path).endswith("chat.html"))
        self.assertEqual(resp.media_type, "text/html")

    def test_chat_security_headers(self):
        resp = asyncio.run(web_router.chat_page())
        csp = resp.headers.get("content-security-policy", "")
        self.assertIn("default-src 'self'", csp)
        self.assertIn("script-src 'self'", csp)
        self.assertIn("connect-src 'self'", csp)
        # blob: needed for generated images + TTS audio, nothing wider.
        self.assertIn("img-src 'self' data: blob:", csp)
        self.assertIn("media-src 'self' blob:", csp)
        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")

    def test_static_assets_present(self):
        for name in [
            "chat.html", "chat.css",
            "chat/app.js", "chat/api.js", "chat/store.js", "chat/prompt.js", "chat/media.js",
        ]:
            self.assertTrue((_STATIC / name).exists(), name)

    def test_no_external_origins_in_chat_assets(self):
        # The chat must be same-origin only: no third-party URLs anywhere in
        # its scripts or markup (CSP already enforces this at runtime).
        for name in ["chat.html", "chat/app.js", "chat/api.js", "chat/store.js", "chat/prompt.js", "chat/media.js"]:
            text = (_STATIC / name).read_text()
            self.assertNotIn("http://", text, name)
            self.assertNotIn("https://", text, name)

    def test_landing_links_to_chat(self):
        text = (_STATIC / "index.html").read_text()
        self.assertIn('href="/chat"', text)


if __name__ == "__main__":
    unittest.main()
