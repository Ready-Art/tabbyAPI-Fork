"""Roleplay Chat page: route, security headers, asset presence, no external
origins beyond the sanctioned BeaverNet endpoint, PWA shell assets."""

import asyncio
import pathlib
import unittest

from endpoints.web import router as web_router

_STATIC = pathlib.Path(web_router.__file__).parent / "static"

# The ONLY external origin the chat may reference: the optional BeaverNet
# text endpoint (browser-direct, CSP connect-src allowlisted on /chat).
_ALLOWED_EXTERNAL = "https://net.beaverai.org"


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
        # /chat allows browser-direct external chat endpoints: BeaverNet plus a
        # user-supplied Custom API (dynamic per-user URL → https/http schemes).
        self.assertIn("https://net.beaverai.org", csp)
        self.assertIn("https:", csp)
        self.assertIn("http:", csp)
        # blob: needed for generated images + TTS audio, nothing wider.
        self.assertIn("img-src 'self' data: blob:", csp)
        self.assertIn("media-src 'self' blob:", csp)
        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")

    def test_static_assets_present(self):
        for name in [
            "chat.html", "chat.css",
            "chat/app.js", "chat/api.js", "chat/store.js", "chat/prompt.js", "chat/media.js",
            "chat/assistant.js", "chat/transcript.js", "chat/markdown.js", "chat/highlight.js",
        ]:
            self.assertTrue((_STATIC / name).exists(), name)

    def test_no_external_origins_in_chat_assets(self):
        # Same-origin only, except the sanctioned BeaverNet endpoint in
        # api.js and URL examples in UI placeholders (localhost + the Custom
        # API "your-host" example). No third-party services hardcoded.
        for name in ["chat.html", "chat/app.js", "chat/api.js", "chat/store.js",
                     "chat/prompt.js", "chat/media.js", "chat/assistant.js",
                     "chat/transcript.js", "chat/markdown.js", "chat/highlight.js"]:
            text = (_STATIC / name).read_text()
            stripped = text.replace(_ALLOWED_EXTERNAL, "")
            stripped = stripped.replace("http://127.0.0.1", "").replace("http://localhost", "")
            stripped = stripped.replace("https://your-host", "")
            self.assertNotIn("http://", stripped, name)
            self.assertNotIn("https://", stripped, name)

    def test_no_external_script_or_style_origins(self):
        text = (_STATIC / "chat.html").read_text()
        import re
        for m in re.finditer(r'(?:src|href)="(https?://[^"]+)"', text):
            self.fail(f"external resource in chat.html: {m.group(1)}")

    def test_landing_links_to_chat(self):
        text = (_STATIC / "index.html").read_text()
        self.assertIn('href="/chat"', text)

    # ---------------------------------------------------------------- PWA

    def test_pwa_assets_present(self):
        for name in [
            "manifest.json", "sw.js", "register-sw.js",
            "icons/icon-192.png", "icons/icon-512.png",
            "icons/icon-180.png", "icons/icon-maskable-512.png",
        ]:
            self.assertTrue((_STATIC / name).exists(), name)

    def test_manifest_fields(self):
        import json
        manifest = json.loads((_STATIC / "manifest.json").read_text())
        self.assertEqual(manifest["start_url"], "/chat")
        self.assertEqual(manifest["display"], "standalone")
        self.assertEqual(manifest["scope"], "/")
        sizes = {i["sizes"] for i in manifest["icons"]}
        self.assertIn("192x192", sizes)
        self.assertIn("512x512", sizes)
        self.assertTrue(any(i.get("purpose") == "maskable" for i in manifest["icons"]))

    def test_chat_html_pwa_meta(self):
        text = (_STATIC / "chat.html").read_text()
        self.assertIn('rel="manifest"', text)
        self.assertIn('apple-mobile-web-app-capable', text)
        self.assertIn('apple-touch-icon', text)
        self.assertIn('name="theme-color"', text)
        self.assertIn("register-sw.js", text)

    def test_sw_route_scope_header(self):
        resp = asyncio.run(web_router.service_worker())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("service-worker-allowed"), "/")
        self.assertTrue(str(resp.path).endswith("sw.js"))

    def test_sw_never_caches_api(self):
        text = (_STATIC / "sw.js").read_text()
        self.assertIn('/v1/', text)
        self.assertIn("return;", text)


if __name__ == "__main__":
    unittest.main()