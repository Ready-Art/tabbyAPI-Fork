/* ReadyArt Chat service worker — installable PWA shell (Android + iOS).
 *
 * Strategy:
 *   - API requests (/v1/*, /api/*) are NEVER cached or intercepted: chat
 *     content and keys must always go straight to the network.
 *   - Pages and /web/static/* assets: network-first with cache fallback
 *     (offline support). Statics carry ?v= cache-bust strings; network-first
 *     also keeps unversioned ES submodules fresh after a deploy.
 *   - Precached shell makes the first offline launch work right after install.
 *
 * Bump VERSION on every deploy that changes static assets.
 */

const VERSION = "20270102b";
const CACHE = "readyart-chat-" + VERSION;

const SHELL = [
  "/chat",
  "/web/static/manifest.json",
  "/web/static/theme.js?v=20261219d",
  "/web/static/chat.css?v=20270102b",
  "/web/static/chat-skin.css?v=20261228d",
  "/web/static/chat/vendor/xterm.css?v=20261226l",
  "/web/static/chat/app.js?v=20270102b",
  "/web/static/chat/api.js?v=20270102b",
  "/web/static/chat/store.js?v=20270102b",
  "/web/static/chat/crypto.js?v=20270102b",
  "/web/static/chat/sync.js?v=20270102b",
  "/web/static/chat/vendor/argon2.js",
  "/web/static/chat/vendor/mlkem.js",
  "/web/static/chat/prompt.js?v=20270102b",
  "/web/static/chat/media.js?v=20270102b",
  "/web/static/chat/cast.js?v=20270102b",
  "/web/static/chat/chargen.js?v=20270102b",
  "/web/static/chat/dice.js?v=20270102b",
  "/web/static/chat/isekai.js?v=20270102b",
  "/web/static/chat/gamer.js?v=20270102b",
  "/web/static/chat/reputation.js?v=20270102b",
  "/web/static/chat/macros.js?v=20270102b",
  "/web/static/chat/commands.js?v=20270102b",
  "/web/static/chat/persona.js?v=20270102b",
  "/web/static/chat/presets.js?v=20270102b",
  "/web/static/chat/assistant.js?v=20270102b",
  "/web/static/chat/subagents.js?v=20270102b",
  "/web/static/chat/terminal.js?v=20270102b",
  "/web/static/chat/openterminal.js?v=20270102b",
  "/web/static/chat/vendor/xterm.js",
  "/web/static/chat/vendor/fit.js",
  "/web/static/chat/browser.js?v=20270102b",
  "/web/static/chat/knowledge.js?v=20270102b",
  "/web/static/chat/tags.js?v=20270102b",
  "/web/static/chat/transcript.js?v=20270102b",
  "/web/static/chat/markdown.js?v=20270102b",
  "/web/static/chat/highlight.js?v=20270102b",
  "/web/static/icons/icon-192.png",
  "/web/static/icons/icon-512.png",
  "/web/static/icons/icon-180.png",
  "/web/static/icons/icon-maskable-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE)
      .then((cache) => Promise.allSettled(SHELL.map((url) => cache.add(url))))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  // API + auth + SSE: always straight to the network, never cached.
  if (url.pathname.startsWith("/v1/") || url.pathname.startsWith("/api/")) return;

  const isStatic = url.pathname.startsWith("/web/static/");
  const isPage = req.mode === "navigate";
  if (!isStatic && !isPage) return;

  event.respondWith(
    fetch(req)
      .then((resp) => {
        if (resp && resp.ok && (isStatic || isPage)) {
          const copy = resp.clone();
          caches.open(CACHE).then((cache) => cache.put(req, copy)).catch(() => {});
        }
        return resp;
      })
      .catch(() =>
        caches.match(req).then((hit) => {
          if (hit) return hit;
          if (isPage) return caches.match("/chat");
          return Response.error();
        })
      )
  );
});