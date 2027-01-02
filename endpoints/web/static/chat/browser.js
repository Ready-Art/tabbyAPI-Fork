// Open-Terminal Browser viewer — pure logic for the chat Browser panel.
// Parses manage_browser results (tab list / page snapshot / screenshot).
// The panel drives create/screenshot/view/delete through the MCP bridge.

import { mcpJson, toolResultImages } from "./assistant.js?v=20270102b";

// manage_browser view → {tabs:[{session_id,url,title,active}], url, title, tree}.
export function parseBrowserView(content) {
  const v = mcpJson(content);
  if (!v || typeof v !== "object") return null;
  const tabs = Array.isArray(v.tabs)
    ? v.tabs.filter((t) => t && t.session_id).map((t) => ({ session_id: t.session_id, url: t.url || "", title: t.title || "", active: !!t.active }))
    : [];
  return {
    tabs,
    session_id: typeof v.session_id === "string" ? v.session_id : null,
    url: typeof v.url === "string" ? v.url : "",
    title: typeof v.title === "string" ? v.title : "",
    tree: typeof v.tree === "string" ? v.tree : "",
  };
}

// manage_browser create → page snapshot (session_id may be present; otherwise
// the panel reads it from the tab list via view).
export function parseBrowserCreate(content) {
  const v = mcpJson(content);
  if (!v || typeof v !== "object") return null;
  return {
    session_id: typeof v.session_id === "string" ? v.session_id : null,
    url: typeof v.url === "string" ? v.url : "",
    title: typeof v.title === "string" ? v.title : "",
  };
}

// manage_browser screenshot → first image data URL (PNG), or null.
export function browserScreenshot(content) {
  const imgs = toolResultImages(content);
  return imgs.length ? imgs[0] : null;
}
