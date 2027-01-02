// Open-Terminal terminal helpers — pure, DOM-free, Node-testable.
// The live Terminal panel now uses a real PTY over WebSocket rendered by
// xterm.js (see openterminal.js + vendor/xterm.js). The manage_terminal MCP
// parsers and the line-buffer ANSI→HTML renderer below are retained as general
// utilities (and for tests); TERM_KEYS drives the panel's touch helper keys.

import { mcpJson } from "./assistant.js?v=20270102b";

// manage_terminal view → {terminals:[{session_id,command}], session_id, output}.
export function parseTerminalView(content) {
  const v = mcpJson(content);
  if (!v || typeof v !== "object") return null;
  const terminals = Array.isArray(v.terminals)
    ? v.terminals.filter((t) => t && t.session_id).map((t) => ({ session_id: t.session_id, command: t.command || null }))
    : [];
  return {
    terminals,
    session_id: typeof v.session_id === "string" ? v.session_id : null,
    output: typeof v.output === "string" ? v.output : "",
  };
}

// manage_terminal create → {session_id}.
export function parseTerminalCreate(content) {
  const v = mcpJson(content);
  return v && typeof v.session_id === "string" ? { session_id: v.session_id } : null;
}

// Literal keystrokes for common control keys (sent via manage_terminal update).
export const TERM_KEYS = {
  enter: "\r",
  tab: "\t",
  escape: "\x1b",
  up: "\x1b[A",
  down: "\x1b[B",
  right: "\x1b[C",
  left: "\x1b[D",
  ctrlc: "\x03",
  ctrld: "\x04",
  ctrlz: "\x1a",
  ctrll: "\x0c",
  backspace: "\x7f",
};

// Strip ANSI/VT escape sequences → plain text (for previews / caps).
export function stripAnsi(s) {
  return String(s == null ? "" : s)
    .replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, "")      // OSC
    .replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, "")              // CSI
    .replace(/\x1b[@-Z\\-_]/g, "")                          // other ESC
    .replace(/\r/g, "");
}

const FG = ["#1e1e1e", "#cd3131", "#0dbc79", "#e5e510", "#2472c8", "#bc3fbc", "#11a8cd", "#e5e5e5"];
const FG_BRIGHT = ["#666666", "#f14c4c", "#23d18b", "#f5f543", "#3b8eea", "#d670d6", "#29b8db", "#ffffff"];

function sgrStyle(state, params) {
  const ps = params.length ? params : [0];
  for (let i = 0; i < ps.length; i++) {
    const p = ps[i];
    if (p === 0) { state.fg = null; state.bg = null; state.bold = false; state.dim = false; state.italic = false; state.underline = false; }
    else if (p === 1) state.bold = true;
    else if (p === 2) state.dim = true;
    else if (p === 3) state.italic = true;
    else if (p === 4) state.underline = true;
    else if (p === 22) { state.bold = false; state.dim = false; }
    else if (p === 23) state.italic = false;
    else if (p === 24) state.underline = false;
    else if (p >= 30 && p <= 37) state.fg = FG[p - 30];
    else if (p === 39) state.fg = null;
    else if (p >= 40 && p <= 47) state.bg = FG[p - 40];
    else if (p === 49) state.bg = null;
    else if (p >= 90 && p <= 97) state.fg = FG_BRIGHT[p - 90];
    else if (p >= 100 && p <= 107) state.bg = FG_BRIGHT[p - 100];
    else if (p === 38 || p === 48) {
      // Extended color: 38;5;n (256) or 38;2;r;g;b (truecolor).
      const target = p === 38 ? "fg" : "bg";
      if (ps[i + 1] === 5 && ps[i + 2] != null) { state[target] = color256(ps[i + 2]); i += 2; }
      else if (ps[i + 1] === 2 && ps[i + 4] != null) { state[target] = `rgb(${ps[i + 2]},${ps[i + 3]},${ps[i + 4]})`; i += 4; }
    }
  }
}

function color256(n) {
  n = Number(n) || 0;
  if (n < 8) return FG[n];
  if (n < 16) return FG_BRIGHT[n - 8];
  if (n < 232) {
    const idx = n - 16;
    const levels = [0, 95, 135, 175, 215, 255];
    return `rgb(${levels[Math.floor(idx / 36) % 6]},${levels[Math.floor(idx / 6) % 6]},${levels[idx % 6]})`;
  }
  const g = 8 + (n - 232) * 10;
  return `rgb(${g},${g},${g})`;
}

function styleCss(st) {
  const parts = [];
  if (st.fg) parts.push("color:" + st.fg);
  if (st.bg) parts.push("background:" + st.bg);
  if (st.bold) parts.push("font-weight:bold");
  if (st.dim) parts.push("opacity:.7");
  if (st.italic) parts.push("font-style:italic");
  if (st.underline) parts.push("text-decoration:underline");
  return parts.join(";");
}

function esc(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

const MAX_LINES = 5000;
const MAX_COLS = 4096;

// Render raw PTY output to HTML. A simplified line-buffer terminal: handles
// printable chars, \n / \r (overwrite) / \b, SGR colors, and clears; ignores
// cursor-positioning and other non-SGR escapes (adequate for shell output).
export function ansiToHtml(raw) {
  const s = String(raw == null ? "" : raw);
  const lines = [];
  let line = [];
  let col = 0;
  const st = { fg: null, bg: null, bold: false, dim: false, italic: false, underline: false };
  const putLine = () => { lines.push(line); line = []; col = 0; if (lines.length > MAX_LINES) lines.splice(0, lines.length - MAX_LINES); };
  const setCell = (ch) => {
    const css = styleCss(st);
    if (col >= MAX_COLS) return;
    line[col] = { ch, css };
    col++;
  };
  let i = 0;
  while (i < s.length) {
    const c = s[i];
    if (c === "\x1b") {
      const next = s[i + 1];
      if (next === "[") {
        // CSI: params then a final byte.
        let j = i + 2;
        let params = "";
        while (j < s.length && /[0-9;?<>!]/.test(s[j])) { params += s[j]; j++; }
        // intermediate bytes
        while (j < s.length && /[ -/]/.test(s[j])) j++;
        const final = s[j];
        if (final === "m") {
          const nums = params.replace(/[?<>!]/g, "").split(";").filter((x) => x !== "").map(Number);
          sgrStyle(st, nums);
        } else if (final === "J") {
          const mode = params.replace(/[?<>!]/g, "");
          if (mode === "2" || mode === "3") { lines.length = 0; line = []; col = 0; }
        } else if (final === "K") {
          const mode = Number(params.replace(/[?<>!]/g, "") || 0);
          if (mode === 0) line.length = Math.min(line.length, col);
          else if (mode === 1) { for (let k = 0; k <= col && k < line.length; k++) line[k] = { ch: " ", css: "" }; }
          else if (mode === 2) line = [];
        }
        i = j + 1;
        continue;
      }
      if (next === "]") {
        // OSC until BEL or ST.
        let j = i + 2;
        while (j < s.length && s[j] !== "\x07" && !(s[j] === "\x1b" && s[j + 1] === "\\")) j++;
        i = (s[j] === "\x07") ? j + 1 : j + 2;
        continue;
      }
      // Other two-byte ESC sequences.
      i += 2;
      continue;
    }
    if (c === "\n") { putLine(); i++; continue; }
    if (c === "\r") { col = 0; i++; continue; }
    if (c === "\b") { col = Math.max(0, col - 1); i++; continue; }
    if (c === "\t") { const nextStop = Math.floor(col / 8) * 8 + 8; while (col < nextStop) setCell(" "); i++; continue; }
    if (c.charCodeAt(0) < 32) { i++; continue; }
    setCell(c);
    i++;
  }
  lines.push(line);
  // Trim a trailing empty line for a cleaner tail.
  if (lines.length > 1 && lines[lines.length - 1].length === 0) lines.pop();
  const html = lines.map((ln) => {
    let out = "";
    let runCss = null;
    let run = "";
    const flush = () => {
      if (!run) return;
      out += runCss ? `<span style="${runCss}">${esc(run)}</span>` : esc(run);
      run = "";
    };
    for (let k = 0; k < ln.length; k++) {
      const cell = ln[k] || { ch: " ", css: "" };
      if (cell.css !== runCss) { flush(); runCss = cell.css; }
      run += cell.ch;
    }
    flush();
    return out;
  }).join("\n");
  return html;
}
