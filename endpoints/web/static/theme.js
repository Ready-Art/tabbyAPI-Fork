/* ReadyArt web theme picker — shared by the landing page, admin console and
   Roleplay Chat. Themes: dark (default), light, winter. The choice persists
   per device (localStorage) and is applied before first paint (this file is
   loaded synchronously in <head>; CSP forbids inline scripts). */
(function () {
  "use strict";
  var KEY = "readyart.theme";
  var DEFAULT = "dark";
  var THEMES = [
    { id: "winter", label: "Winter ❄" },
    { id: "light", label: "Light" },
    { id: "dark", label: "Dark" }
  ];
  var IDS = THEMES.map(function (t) { return t.id; });
  var current = DEFAULT;

  function valid(t) { return IDS.indexOf(t) !== -1; }

  function read() {
    try {
      var t = localStorage.getItem(KEY);
      return valid(t) ? t : DEFAULT;
    } catch (e) {
      return DEFAULT; // storage blocked (private mode) -> session-only choice
    }
  }

  var THEME_COLORS = { dark: "#161922", light: "#ffffff", winter: "#ffffff" };

  function apply(t) {
    document.documentElement.dataset.theme = t;
    // PWA / mobile browser chrome follows the theme (meta exists on /chat).
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", THEME_COLORS[t] || THEME_COLORS.dark);
  }

  function emit(t) {
    try {
      document.dispatchEvent(new CustomEvent("themechange", { detail: { theme: t }, bubbles: true }));
    } catch (e) { /* CustomEvent unavailable — selects still work */ }
  }

  function syncSelects() {
    var sels = document.querySelectorAll("select[data-theme-select]");
    for (var i = 0; i < sels.length; i++) sels[i].value = current;
  }

  function set(t) {
    if (!valid(t)) t = DEFAULT;
    current = t;
    apply(t);
    try { localStorage.setItem(KEY, t); } catch (e) { /* best-effort persist */ }
    syncSelects();
    emit(t);
  }

  function bindSelect(sel) {
    if (!sel || sel.dataset.themeBound) return;
    sel.dataset.themeBound = "1";
    sel.innerHTML = THEMES.map(function (t) {
      return '<option value="' + t.id + '">' + t.label + "</option>";
    }).join("");
    sel.value = current;
    sel.addEventListener("change", function () { set(sel.value); });
  }

  function init() {
    var sels = document.querySelectorAll("select[data-theme-select]");
    for (var i = 0; i < sels.length; i++) bindSelect(sels[i]);
  }

  current = read();
  apply(current);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();

  // Keep other open tabs in sync with the device-wide choice.
  window.addEventListener("storage", function (e) {
    if (e.key !== KEY) return;
    current = read();
    apply(current);
    syncSelects();
    emit(current);
  });

  window.Theme = {
    get: function () { return current; },
    set: set,
    themes: THEMES,
    default: DEFAULT,
    bindSelect: bindSelect
  };
})();