"use strict";
/* Admin console: registration approval + key/usage management.
   Admin key lives in sessionStorage (this tab only); sent as X-Admin-Key.
   No cookies. All dynamic content via textContent. */

const $ = (id) => document.getElementById(id);
const KEY_STORAGE = "tabby_admin_key";

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}

function getKey() { return sessionStorage.getItem(KEY_STORAGE) || ""; }

async function api(path, opts) {
  opts = opts || {};
  opts.headers = Object.assign({}, opts.headers, { "X-Admin-Key": getKey() });
  if (opts.body && !opts.headers["Content-Type"]) opts.headers["Content-Type"] = "application/json";
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch (e) { /* non-JSON */ }
  if (res.status === 401) {
    logout();
    throw new Error("Admin key rejected — logged out.");
  }
  if (!res.ok) {
    const msg = data && data.detail ? data.detail : `Request failed (${res.status})`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data;
}

function setMsg(node, text, ok) {
  node.textContent = text;
  node.className = "msg " + (ok ? "ok" : "err");
}

function fmtTime(ts) {
  if (!ts) return "–";
  const d = new Date(ts * 1000);
  return d.toLocaleString();
}

function fmtAgo(ts) {
  if (!ts) return "never";
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return Math.floor(s) + " s ago";
  if (s < 3600) return Math.floor(s / 60) + " m ago";
  if (s < 86400) return Math.floor(s / 3600) + " h ago";
  return Math.floor(s / 86400) + " d ago";
}

/* Styled confirmation dialog for destructive key actions. Resolves true only
   on an explicit Confirm click; Cancel / Esc / backdrop resolve false, so a
   stray click or keystroke can never fire the action. */
let confirmResolve = null;
function confirmAction(opts) {
  return new Promise((resolve) => {
    $("confirm-title").textContent = opts.title || "Are you sure?";
    $("confirm-body").textContent = opts.body || "";
    const ok = $("confirm-ok");
    ok.textContent = opts.okLabel || "Confirm";
    ok.className = opts.danger === false ? "" : "danger";
    confirmResolve = resolve;
    $("confirm-dialog").showModal();
    $("confirm-cancel").focus();
  });
}
function settleConfirm(val) {
  $("confirm-dialog").close();
  if (confirmResolve) { const r = confirmResolve; confirmResolve = null; r(val); }
}
$("confirm-ok").addEventListener("click", () => settleConfirm(true));
$("confirm-cancel").addEventListener("click", () => settleConfirm(false));
$("confirm-dialog").addEventListener("cancel", () => { if (confirmResolve) { const r = confirmResolve; confirmResolve = null; r(false); } });

/* ---------------------------------------------------------------- login */
function logout() {
  sessionStorage.removeItem(KEY_STORAGE);
  $("console").hidden = true;
  $("login-card").hidden = false;
  $("logout-btn").hidden = true;
  $("admin-key").value = "";
}

async function doLogin(ev) {
  ev.preventDefault();
  const key = $("admin-key").value.trim();
  const msg = $("login-msg");
  msg.textContent = "";
  if (!key) return;
  $("login-btn").disabled = true;
  try {
    const res = await fetch("/v1/web/admin/login", { method: "POST", headers: { "X-Admin-Key": key } });
    if (!res.ok) {
      const data = await res.json().catch(() => null);
      throw new Error(data && data.detail ? data.detail : `Login failed (${res.status})`);
    }
    sessionStorage.setItem(KEY_STORAGE, key);
    $("admin-key").value = "";
    enterConsole();
  } catch (e) {
    setMsg(msg, e.message, false);
  } finally {
    $("login-btn").disabled = false;
  }
}

function enterConsole() {
  $("login-card").hidden = true;
  $("console").hidden = false;
  $("logout-btn").hidden = false;
  refreshRegs();
  refreshKeys();
  refreshLimits();
  refreshVote();
}

/* ---------------------------------------------------------------- search */
function matches(q, values) {
  if (!q) return true;
  return values.some((v) => String(v || "").toLowerCase().includes(q));
}

/* ---------------------------------------------------------------- registrations */
let lastRegsData = null;

async function refreshRegs() {
  try {
    lastRegsData = await api("/v1/web/admin/registrations");
    renderRegs();
  } catch (e) {
    setMsg($("reg-msg"), e.message, false);
  }
}

function renderRegs() {
  const tbody = $("reg-tbody");
  const msg = $("reg-msg");
  if (!lastRegsData) return;
  const q = $("reg-search").value.trim().toLowerCase();
  const all = (lastRegsData.registrations || []).slice().sort((a, b) => b.created - a.created);
  const regs = all.filter((r) => matches(q, [r.user, r.contact, r.ip, r.status, r.note]));
  $("reg-count").textContent = q ? `${regs.length} of ${all.length}` : `${all.length} total`;
  const sp = $("stat-pending");
  if (sp) sp.textContent = String(all.filter((r) => r.status === "pending").length);
  tbody.textContent = "";
  if (!regs.length) {
    const tr = el("tr");
    const td = el("td");
    td.colSpan = 7;
    const box = el("div", "empty-state");
    box.appendChild(el("span", "empty-ico", q ? "🔍" : "📭"));
    box.appendChild(el("span", null, q ? "No matches." : "No registration requests."));
    td.appendChild(box);
    tr.appendChild(td);
    tbody.appendChild(tr);
  }
  for (const r of regs) {
      const tr = el("tr");
      tr.appendChild(el("td", null, r.user));
      tr.appendChild(el("td", null, r.contact || "–"));
      tr.appendChild(el("td", "mono small", r.ip || "–"));
      tr.appendChild(el("td", "num", fmtTime(r.created)));
      const st = el("td");
      const cls = r.status === "approved" || r.status === "claimed" ? "on" : r.status === "pending" ? "warn" : "off";
      st.appendChild(el("span", "badge " + cls, r.status));
      tr.appendChild(st);
      tr.appendChild(el("td", "dim small", r.note || ""));
      const act = el("td", "act-cell");
      const grp = el("span", "act-group");
      if (r.status === "pending") {
        const ok = el("button", "small", "✓ Approve");
        ok.title = "Approve — creates a text-only key the requester can claim";
        ok.onclick = async () => {
          ok.disabled = true;
          try {
            await api("/v1/web/admin/registrations/approve", { method: "POST", body: JSON.stringify({ id: r.id }) });
            setMsg(msg, `Approved ${r.user}. They can now claim their key.`, true);
            refreshRegs(); refreshKeys();
          } catch (e) { setMsg(msg, e.message, false); ok.disabled = false; }
        };
        const no = el("button", "secondary small", "✕ Deny");
        no.title = "Deny this request (optional note)";
        no.onclick = async () => {
          const note = window.prompt("Optional denial note (shown to you, not the requester):", "") || "";
          no.disabled = true;
          try {
            await api("/v1/web/admin/registrations/deny", { method: "POST", body: JSON.stringify({ id: r.id, note }) });
            setMsg(msg, `Denied ${r.user}.`, true);
            refreshRegs();
          } catch (e) { setMsg(msg, e.message, false); no.disabled = false; }
        };
        grp.appendChild(ok);
        grp.appendChild(no);
      }
      const del = el("button", "danger small", "🗑 Remove");
      del.title = "Delete this registration entry (does not revoke an issued key)";
      del.onclick = async () => {
        const yes = await confirmAction({
          title: `Remove registration for ${r.user || "(unnamed)"}?`,
          body: `Deletes this ${r.status} request from the list. This cannot be undone. An already-issued key is not affected.`,
          okLabel: "Remove",
        });
        if (!yes) return;
        try {
          await api("/v1/web/admin/registrations/remove", { method: "POST", body: JSON.stringify({ id: r.id }) });
          setMsg(msg, `Removed registration for ${r.user}.`, true);
          refreshRegs();
        } catch (e) { setMsg(msg, e.message, false); }
      };
      grp.appendChild(del);
      act.appendChild(grp);
      tr.appendChild(act);
      tbody.appendChild(tr);
  }
}

/* ---------------------------------------------------------------- keys */
let lastKeysData = null;

async function refreshKeys() {
  try {
    const data = await api("/v1/web/admin/usage");
    lastKeysData = data;
    defaultLimits = data.default_limits || {};
    $("expiry-note").textContent = data.unused_key_days > 0
      ? `Keys unused for ${data.unused_key_days} days are removed automatically (hourly sweep).`
      : "Automatic unused-key removal is disabled.";
    renderKeys();
  } catch (e) {
    setMsg($("keys-msg"), e.message, false);
  }
}

function renderKeys() {
  const tbody = $("keys-tbody");
  const msg = $("keys-msg");
  if (!lastKeysData) return;
  const q = $("keys-search").value.trim().toLowerCase();
  const all = lastKeysData.keys || [];
  const keys = all.filter((k) => matches(q, [k.user, k.key, k.ip]));
  $("keys-count").textContent = q ? `${keys.length} of ${all.length}` : `${all.length} total`;
  const sk = $("stat-keys"); if (sk) sk.textContent = String(all.length);
  const sb = $("stat-banned"); if (sb) sb.textContent = String(all.filter((k) => k.banned).length);
  tbody.textContent = "";
  if (!keys.length) {
    const tr = el("tr");
    const td = el("td");
    td.colSpan = 10;
    const box = el("div", "empty-state");
    box.appendChild(el("span", "empty-ico", q ? "🔍" : "🔑"));
    box.appendChild(el("span", null, q ? "No matches." : "No user keys."));
    td.appendChild(box);
    tr.appendChild(td);
    tbody.appendChild(tr);
  }
  for (const k of keys) {
      const tr = el("tr");
      if (k.banned) tr.classList.add("row-banned");

      // User + immutable registrant IP + banned badge.
      const userTd = el("td");
      const nameRow = el("div", "cell-main", k.user || "(unnamed)");
      if (k.banned) {
        const bb = el("span", "badge bad", "banned");
        bb.style.marginLeft = "6px";
        nameRow.appendChild(bb);
      }
      userTd.appendChild(nameRow);
      const ipSub = el("span", "cell-sub mono", k.ip || "–");
      ipSub.title = "Registrant IP — immutable";
      userTd.appendChild(ipSub);
      const ips = k.ips || [];
      const ipBtn = el("button", "secondary small", `🌐 IPs (${ips.length})`);
      ipBtn.title = "Login IP history — every IP that has authenticated with this key";
      ipBtn.onclick = () => openIps(k);
      userTd.appendChild(ipBtn);
      tr.appendChild(userTd);

      // Masked key with a reveal toggle.
      const keyTd = el("td", "mono small");
      const masked = k.key.slice(0, 4) + "…" + k.key.slice(-4);
      const span = el("span", null, masked);
      const reveal = el("button", "ghost small", "👁");
      reveal.title = "Show key";
      reveal.onclick = () => {
        if (span.textContent === masked) { span.textContent = k.key; reveal.textContent = "🙈"; reveal.title = "Hide key"; }
        else { span.textContent = masked; reveal.textContent = "👁"; reveal.title = "Show key"; }
      };
      keyTd.appendChild(span);
      keyTd.appendChild(reveal);
      tr.appendChild(keyTd);

      // Requests: lifetime authenticated-request count + last-used.
      const useTd = el("td", "num");
      useTd.appendChild(el("div", "cell-main", (k.requests || 0).toLocaleString()));
      const lastSub = el("span", "cell-sub", fmtAgo(k.last_used));
      lastSub.title = "Last request: " + fmtTime(k.last_used);
      useTd.appendChild(lastSub);
      tr.appendChild(useTd);

      // Permission toggle switches.
      for (const [field, endpoint] of [
        ["allow_embeddings", "/v1/auth/keys/embeddings"],
        ["allow_rerank", "/v1/auth/keys/rerank"],
        ["allow_vision", "/v1/auth/keys/vision"],
        ["allow_tts", "/v1/auth/keys/tts"],
        ["allow_comfyui", "/v1/auth/keys/comfyui"],
        ["allow_mcp", "/v1/auth/keys/mcp"],
      ]) {
        const td = el("td", "perm-cell");
        const wrap = el("span", "perm-wrap");
        const cb = el("input", "perm");
        cb.type = "checkbox";
        cb.checked = !!k[field];
        cb.title = `${field.replace("allow_", "")} access for this key`;
        cb.onchange = async () => {
          try {
            await api(endpoint, { method: "POST", body: JSON.stringify({ key: k.key, allowed: cb.checked }) });
            setMsg(msg, `${k.user}: ${field.replace("allow_", "")} ${cb.checked ? "granted" : "revoked"}.`, true);
          } catch (e) { setMsg(msg, e.message, false); cb.checked = !cb.checked; }
        };
        wrap.appendChild(cb);
        if (field === "allow_mcp") {
          const n = (k.mcp_allowed_urls || []).length;
          const ub = el("button", "secondary small", n ? `URLs (${n})` : "URLs…");
          ub.title = "Per-key MCP URL allowlist — narrows the server's global mcp.allowed_urls boundary";
          ub.onclick = () => openMcpUrls(k, cb);
          wrap.appendChild(ub);
        }
        td.appendChild(wrap);
        tr.appendChild(td);
      }

      // Actions: ban/remove, then sync maintenance.
      const act = el("td", "act-cell");
      const grp = el("span", "act-group");
      const ban = el("button", "secondary small", k.banned ? "✅ Unban" : "⛔ Ban");
      ban.title = k.banned ? "Lift the ban — the key works again" : "Ban this key (blocks all use incl. sync)";
      ban.onclick = async () => {
        const yes = await confirmAction({
          title: `${k.banned ? "Unban" : "Ban"} ${k.user || "(unnamed)"}?`,
          body: k.banned
            ? "Lift the ban — this key will work again immediately."
            : "This blocks the key from all use (including encrypted sync) until you unban it.",
          okLabel: k.banned ? "Unban" : "Ban",
          danger: !k.banned,
        });
        if (!yes) return;
        try {
          await api("/v1/auth/keys/ban", { method: "POST", body: JSON.stringify({ key: k.key, banned: !k.banned }) });
          refreshKeys();
        } catch (e) { setMsg(msg, e.message, false); }
      };
      const rm = el("button", "danger small", "🗑 Remove");
      rm.title = "Permanently remove this key";
      rm.onclick = async () => {
        const yes = await confirmAction({
          title: `Remove key for ${k.user || "(unnamed)"}?`,
          body: "This permanently deletes the API key. This cannot be undone.",
          okLabel: "Remove",
        });
        if (!yes) return;
        try {
          await api("/v1/auth/keys/remove", { method: "POST", body: JSON.stringify({ key: k.key }) });
          setMsg(msg, "Key removed.", true);
          refreshKeys();
        } catch (e) { setMsg(msg, e.message, false); }
      };
      grp.appendChild(ban);
      grp.appendChild(rm);
      grp.appendChild(el("span", "act-sep"));
      const cs = el("button", "secondary small", "🧹 Clear sync");
      cs.title = "Delete this key's encrypted sync data (records + manifest); keeps the passphrase";
      cs.onclick = async () => {
        const yes = await confirmAction({
          title: `Clear sync data for ${k.user || "(unnamed)"}?`,
          body: "Deletes their cloud chats (records + manifest) but keeps their passphrase. This cannot be undone.",
          okLabel: "Clear sync",
        });
        if (!yes) return;
        try {
          const r = await api("/v1/auth/keys/sync-clear", { method: "POST", body: JSON.stringify({ key: k.key }) });
          setMsg(msg, (r && r.detail) || "Sync data cleared.", true);
        } catch (e) { setMsg(msg, e.message, false); }
      };
      const rs = el("button", "danger small", "♻️ Reset sync");
      rs.title = "Delete data + salt so the user can set a NEW passphrase (forgotten-passphrase reset)";
      rs.onclick = async () => {
        const yes = await confirmAction({
          title: `RESET sync for ${k.user || "(unnamed)"}?`,
          body: "Deletes cloud data AND the salt — they must set a NEW passphrase next login. Old data is unrecoverable. This cannot be undone.",
          okLabel: "Reset sync",
        });
        if (!yes) return;
        try {
          const r = await api("/v1/auth/keys/sync-reset", { method: "POST", body: JSON.stringify({ key: k.key }) });
          setMsg(msg, (r && r.detail) || "Sync reset.", true);
        } catch (e) { setMsg(msg, e.message, false); }
      };
      grp.appendChild(cs);
      grp.appendChild(rs);
      act.appendChild(grp);
      tr.appendChild(act);
      tbody.appendChild(tr);
  }
}

/* ---------------------------------------------------------------- limits editor */
const LIMIT_FIELDS = [
  ["max_tokens", "Max generated tokens / request"],
  ["max_prompt_tokens", "Max prompt tokens"],
  ["token_budget_per_min", "Uncached input tokens / min"],
  ["token_budget_per_hour", "Uncached input tokens / hour"],
  ["rate_per_sec", "Requests / second"],
  ["rate_per_min", "Requests / minute"],
  ["rate_per_hour", "Requests / hour"],
];
let defaultLimits = {};
let rawKeys = [];

function renderLimitFields() {
  const box = $("limits-fields");
  box.textContent = "";
  const key = $("limits-key").value;
  const uk = rawKeys.find((k) => k.key === key);
  for (const [field, label] of LIMIT_FIELDS) {
    const wrap = el("div");
    const lab = el("label", null, label);
    lab.htmlFor = "lim-" + field;
    const inp = el("input");
    inp.type = "number";
    inp.min = "0";
    inp.id = "lim-" + field;
    inp.placeholder = "default (" + (defaultLimits[field] || 0) + ")";
    const v = uk ? uk[field] : null;
    if (v !== null && v !== undefined) inp.value = String(v);
    wrap.appendChild(lab);
    wrap.appendChild(inp);
    box.appendChild(wrap);
  }
}

async function refreshLimits() {
  try {
    const data = await api("/v1/auth/keys");
    rawKeys = data.keys || [];
    const sel = $("limits-key");
    const prev = sel.value;
    sel.textContent = "";
    for (const k of rawKeys) {
      const opt = el("option", null, (k.user || "(unnamed)") + " · " + k.key.slice(0, 4) + "…");
      opt.value = k.key;
      sel.appendChild(opt);
    }
    if (prev && rawKeys.some((k) => k.key === prev)) sel.value = prev;
    renderLimitFields();
  } catch (e) {
    setMsg($("limits-msg"), e.message, false);
  }
}

async function doSaveLimits(ev) {
  ev.preventDefault();
  const msg = $("limits-msg");
  const key = $("limits-key").value;
  if (!key) { setMsg(msg, "No key selected.", false); return; }
  const limits = {};
  for (const [field] of LIMIT_FIELDS) {
    const raw = $("lim-" + field).value.trim();
    limits[field] = raw === "" ? null : Math.max(0, parseInt(raw, 10) || 0);
  }
  try {
    await api("/v1/auth/keys/limits", { method: "POST", body: JSON.stringify({ key, limits }) });
    setMsg(msg, "Limits saved — effective immediately.", true);
    refreshLimits();
    refreshKeys();
  } catch (e) {
    setMsg(msg, e.message, false);
  }
}

async function doAddKey(ev) {
  ev.preventDefault();
  const msg = $("keys-msg");
  const user = $("addkey-user").value.trim();
  if (!user) return;
  try {
    const res = await api("/v1/auth/keys/add", { method: "POST", body: JSON.stringify({ user }) });
    setMsg(msg, `Key created for ${res.user}: ${res.key} (copy it now — share only with the owner).`, true);
    $("addkey-user").value = "";
    refreshKeys();
  } catch (e) {
    setMsg(msg, e.message, false);
  }
}

/* ---------------------------------------------------------------- MCP URLs editor */
let mcpUrlsKey = null;
let mcpUrlsCb = null;

function openMcpUrls(k, cb) {
  mcpUrlsKey = k.key;
  mcpUrlsCb = cb;
  $("mcp-urls-user").textContent = k.user || "(unnamed)";
  $("mcp-urls-text").value = (k.mcp_allowed_urls || []).join("\n");
  setMsg($("mcp-urls-msg"), "", true);
  $("mcp-urls-dialog").showModal();
}

async function saveMcpUrls(clear) {
  const msg = $("mcp-urls-msg");
  const lines = clear ? []
    : $("mcp-urls-text").value.split("\n").map((s) => s.trim()).filter(Boolean);
  try {
    await api("/v1/auth/keys/mcp", {
      method: "POST",
      body: JSON.stringify({
        key: mcpUrlsKey,
        allowed: mcpUrlsCb ? mcpUrlsCb.checked : true,
        allowed_urls: lines,
      }),
    });
    $("mcp-urls-dialog").close();
    setMsg($("keys-msg"), clear
      ? "MCP URL narrowing cleared — the key inherits the server boundary."
      : "MCP URLs saved — effective immediately.", true);
    refreshKeys();
  } catch (e) {
    setMsg(msg, e.message, false);
  }
}

/* ---------------------------------------------------------------- IP history */
function openIps(k) {
  $("ips-user").textContent = k.user || "(unnamed)";
  const tbody = $("ips-tbody");
  tbody.textContent = "";
  const ips = k.ips || [];
  if (!ips.length) {
    const tr = el("tr");
    const td = el("td");
    td.colSpan = 4;
    const box = el("div", "empty-state");
    box.appendChild(el("span", "empty-ico", "🌐"));
    box.appendChild(el("span", null, "No login IPs recorded yet."));
    td.appendChild(box);
    tr.appendChild(td);
    tbody.appendChild(tr);
  }
  for (const e of ips) {
    const tr = el("tr");
    tr.appendChild(el("td", "mono small", e.ip));
    const last = el("td", "num", fmtTime(e.last));
    last.title = fmtAgo(e.last);
    tr.appendChild(last);
    tr.appendChild(el("td", "num small dim", fmtTime(e.first)));
    tr.appendChild(el("td", "num", String(e.count || 0)));
    tbody.appendChild(tr);
  }
  $("ips-dialog").showModal();
}

/* ---------------------------------------------------------------- model switching */
let lastVote = null;

async function refreshVote() {
  try {
    lastVote = await api("/v1/web/vote");
    renderModelPanel();
  } catch (e) { /* keep last state */ }
}

function renderModelPanel() {
  const v = lastVote;
  if (!v) return;
  $("model-current").textContent = v.current_model ? `· now serving: ${v.current_model}` : "· no model loaded";
  const sm = $("stat-model"); if (sm) sm.textContent = v.current_model || "none";
  const configured = new Set(v.configured || []);
  const sel = $("model-select");
  const prev = sel.value;
  sel.textContent = "";
  for (const m of v.models || []) {
    const o = el("option", null, m + (m === v.current_model ? " (current)" : "") + (configured.has(m) ? " ⚙" : ""));
    o.value = m;
    if (m === v.current_model) o.disabled = true;
    sel.appendChild(o);
  }
  if (prev && [...sel.options].some((o) => o.value === prev && !o.disabled)) sel.value = prev;
  const cfgSel = $("model-cfg-select");
  const cfgPrev = cfgSel.value;
  cfgSel.textContent = "";
  for (const m of v.models || []) {
    const o = el("option", null, m + (configured.has(m) ? " ⚙" : " — no config"));
    o.value = m;
    cfgSel.appendChild(o);
  }
  if (cfgPrev && [...cfgSel.options].some((o) => o.value === cfgPrev)) cfgSel.value = cfgPrev;
  $("model-cfg-count").textContent = `(${configured.size}/${(v.models || []).length} configured)`;
  $("model-switch-btn").disabled = !!v.switching;
  $("vote-cancel-btn").hidden = !v.proposal;
  const st = $("vote-admin-status");
  if (v.switching) {
    const s = v.switching;
    st.textContent = `⏳ Switching to ${s.target} — ${s.phase}${s.total ? ` (${s.loaded}/${s.total} modules)` : ""}…`;
  } else if (v.proposal) {
    const p = v.proposal;
    st.textContent = `🗳 Community vote: switch to ${p.target} — ${p.yes}/${p.needed} yes, ${p.expires_in}s left, proposed by ${p.proposer}. Voters: ${(p.voters || []).join(", ")}.`;
  } else if (v.last_result) {
    const r = v.last_result;
    st.textContent = `Last switch: ${r.kind} → ${r.target}${r.error ? " (" + r.error + ")" : ""}${r.rolled_back ? " [rolled back]" : ""} at ${fmtTime(r.at)}.`;
  } else {
    st.textContent = "";
  }
}

/* Per-model load config editor (tabby_config.yml in the model dir). */
function cfgSummaryText(s) {
  if (!s) return "";
  const split = s.gpu_split && s.gpu_split.length ? `[${s.gpu_split.join(", ")}]` : (s.gpu_split_auto ? "auto" : "—");
  return `Effective: ${s.tensor_parallel ? "TP" : "single/SP"} · split ${split} · cache ${s.cache_size ?? "default"} · batch ${s.max_batch_size} · draft ${s.draft}`;
}

async function loadModelConfig(prefillBaseline = false) {
  const model = $("model-cfg-select").value;
  if (!model) return;
  try {
    const info = await api(`/v1/web/admin/model_config?model=${encodeURIComponent(model)}`);
    if (prefillBaseline || !info.exists) {
      $("model-cfg-yaml").value = info.baseline_yaml;
      setMsg($("model-cfg-msg"), info.exists
        ? "Showing the current server config (replaces the editor content — Save to overwrite)."
        : "No saved config for this model — showing the current server config as a starting point.", true);
    } else {
      $("model-cfg-yaml").value = info.yaml;
      setMsg($("model-cfg-msg"), `Loaded saved config for ${model}.`, true);
    }
    $("model-cfg-summary").textContent = cfgSummaryText(info.summary);
  } catch (e) {
    setMsg($("model-cfg-msg"), e.message, false);
  }
}

async function saveModelConfig() {
  const model = $("model-cfg-select").value;
  if (!model) return;
  try {
    lastVote = await api("/v1/web/admin/model_config", {
      method: "POST",
      body: JSON.stringify({ model, yaml: $("model-cfg-yaml").value }),
    });
    renderModelPanel();
    setMsg($("model-cfg-msg"), `Config saved for ${model}.`, true);
    const info = await api(`/v1/web/admin/model_config?model=${encodeURIComponent(model)}`);
    $("model-cfg-summary").textContent = cfgSummaryText(info.summary);
  } catch (e) {
    setMsg($("model-cfg-msg"), e.message, false);
  }
}

async function removeModelConfig() {
  const model = $("model-cfg-select").value;
  if (!model) return;
  if (!confirm(`Remove the per-model config for "${model}"? It will load with the server config only, and community votes for it will be blocked.`)) return;
  try {
    lastVote = await api("/v1/web/admin/model_config", {
      method: "POST",
      body: JSON.stringify({ model, yaml: "" }),
    });
    renderModelPanel();
    $("model-cfg-yaml").value = "";
    $("model-cfg-summary").textContent = "";
    setMsg($("model-cfg-msg"), `Config removed for ${model}.`, true);
  } catch (e) {
    setMsg($("model-cfg-msg"), e.message, false);
  }
}

async function doModelSwitch() {
  const model = $("model-select").value;
  if (!model) return;
  if (!confirm(`Switch the server to "${model}" now? In-flight requests will be aborted.`)) return;
  $("model-switch-btn").disabled = true;
  try {
    lastVote = await api("/v1/web/admin/switch", { method: "POST", body: JSON.stringify({ model }) });
    renderModelPanel();
    setMsg($("model-msg"), `Switch to ${model} started.`, true);
  } catch (e) {
    setMsg($("model-msg"), e.message, false);
    refreshVote();
  }
}

async function doVoteCancel() {
  try {
    lastVote = await api("/v1/web/admin/vote/cancel", { method: "POST" });
    renderModelPanel();
    setMsg($("model-msg"), "Vote cancelled.", true);
  } catch (e) {
    setMsg($("model-msg"), e.message, false);
  }
}

/* ---------------------------------------------------------------- tabs/boot */
function showTab(which) {
  $("tab-reg").classList.toggle("active", which === "reg");
  $("tab-keys").classList.toggle("active", which === "keys");
  $("panel-reg").hidden = which !== "reg";
  $("panel-keys").hidden = which !== "keys";
}

$("login-form").addEventListener("submit", doLogin);
$("logout-btn").addEventListener("click", logout);
$("tab-reg").addEventListener("click", () => showTab("reg"));
$("tab-keys").addEventListener("click", () => showTab("keys"));
$("reg-refresh").addEventListener("click", refreshRegs);
$("keys-refresh").addEventListener("click", () => { refreshKeys(); refreshLimits(); });
$("reg-search").addEventListener("input", renderRegs);
$("keys-search").addEventListener("input", renderKeys);
$("addkey-form").addEventListener("submit", doAddKey);
$("limits-form").addEventListener("submit", doSaveLimits);
$("limits-key").addEventListener("change", renderLimitFields);
$("mcp-urls-save").addEventListener("click", () => saveMcpUrls(false));
$("mcp-urls-clear").addEventListener("click", () => saveMcpUrls(true));
$("mcp-urls-cancel").addEventListener("click", () => $("mcp-urls-dialog").close());
$("ips-close").addEventListener("click", () => $("ips-dialog").close());
$("reg-clear").addEventListener("click", async () => {
  const yes = await confirmAction({
    title: "Clear processed registrations?",
    body: "Deletes all approved, claimed and denied requests. Pending requests are kept. This cannot be undone.",
    okLabel: "Clear processed",
  });
  if (!yes) return;
  try {
    const r = await api("/v1/web/admin/registrations/clear", { method: "POST" });
    setMsg($("reg-msg"), `Cleared ${(r && r.removed) || 0} processed request(s).`, true);
    refreshRegs();
  } catch (e) { setMsg($("reg-msg"), e.message, false); }
});
$("model-switch-btn").addEventListener("click", doModelSwitch);
$("vote-cancel-btn").addEventListener("click", doVoteCancel);
$("model-cfg-load").addEventListener("click", () => loadModelConfig(false));
$("model-cfg-baseline").addEventListener("click", () => loadModelConfig(true));
$("model-cfg-save").addEventListener("click", saveModelConfig);
$("model-cfg-remove").addEventListener("click", removeModelConfig);

if (getKey()) enterConsole();
setInterval(() => {
  if (!$("console").hidden && !$("panel-reg").hidden) refreshRegs();
}, 15000);
setInterval(() => {
  if (!$("console").hidden) refreshVote();
}, 3000);
