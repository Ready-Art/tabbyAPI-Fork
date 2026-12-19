// PWA service-worker registration (separate file: CSP script-src 'self'
// forbids inline scripts). Registration failures are non-fatal — the chat
// works fine without the worker (no offline shell / install prompt).
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/sw.js", { scope: "/" }).catch(() => {});
  });
}