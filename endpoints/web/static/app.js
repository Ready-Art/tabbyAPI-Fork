"use strict";
/* Landing page logic. Self-contained (no external assets). All dynamic text is
   inserted via textContent -- never innerHTML -- so server/user data cannot
   inject markup. */

const $ = (id) => document.getElementById(id);
// Chart series colors per theme (light/winter need darker hues for contrast).
const PALETTE_DARK = ["#e8a33d", "#5fa8d3", "#4caf7d", "#c678dd", "#e06c5f", "#dcdcaa", "#56b6c2", "#be5046"];
const PALETTE_LIGHT = ["#b97a1a", "#2b74b4", "#2e8b5f", "#9440b8", "#c2453a", "#8a7a10", "#1f8a99", "#a33a30"];
function pal(i) {
  const t = document.documentElement.dataset.theme;
  const p = (t === "light" || t === "winter") ? PALETTE_LIGHT : PALETTE_DARK;
  return p[i % p.length];
}
function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}
function hexA(hex, a) {
  const m = /^#([0-9a-f]{6})$/i.exec(hex || "");
  if (!m) return `rgba(128,128,128,${a})`;
  const n = parseInt(m[1], 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}
// Readable text color for a server-branded accent (branding overrides the
// theme accent, so its foreground must be derived from the accent itself).
function accentFg(hex) {
  const m = /^#([0-9a-f]{6})$/i.exec(hex || "");
  if (!m) return "";
  const n = parseInt(m[1], 16);
  const lin = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
  const L = 0.2126 * lin(n >> 16) + 0.7152 * lin((n >> 8) & 255) + 0.0722 * lin(n & 255);
  return L > 0.197 ? "#14161a" : "#ffffff";
}

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = String(text);
  return n;
}

function kvRow(container, key, value) {
  container.appendChild(el("div", "k", key));
  const v = el("div", "v");
  if (value instanceof Node) v.appendChild(value);
  else v.textContent = value === null || value === undefined ? "–" : String(value);
  container.appendChild(v);
}

function badge(on, onText, offText) {
  return el("span", "badge " + (on ? "on" : "off"), on ? onText : offText);
}

function fmtNum(v, digits) {
  if (v === null || v === undefined || isNaN(v)) return "–";
  return Number(v).toFixed(digits === undefined ? 0 : digits);
}

function fmtK(v) {
  if (!v && v !== 0) return "–";
  return v >= 1000 ? Math.round(v / 1000) + "k" : String(v);
}

function fmtUptime(s) {
  if (!s && s !== 0) return "–";
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d > 0 ? `${d}d ${h}h` : h > 0 ? `${h}h ${m}m` : `${m}m`;
}

function fmtClock(ts) {
  const d = new Date(ts * 1000);
  return d.toTimeString().slice(0, 5);
}

function setMeter(id, pct) {
  const bar = $(id);
  if (!bar) return;
  const p = Math.max(0, Math.min(100, pct || 0));
  bar.style.width = p + "%";
  bar.className = p >= 95 ? "full" : p >= 75 ? "hot" : "";
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch (e) { /* non-JSON */ }
  if (!res.ok) {
    const msg = data && data.detail ? data.detail : `Request failed (${res.status})`;
    const err = new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    err.status = res.status;
    throw err;
  }
  return data;
}

function copyText(text, btn) {
  const done = () => { const t = btn.textContent; btn.textContent = "Copied!"; setTimeout(() => (btn.textContent = t), 1500); };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
  } else fallbackCopy(text, done);
}
function fallbackCopy(text, done) {
  const ta = document.createElement("textarea");
  ta.value = text; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  try { document.execCommand("copy"); done(); } catch (e) { /* user copies manually */ }
  document.body.removeChild(ta);
}

/* ---------------------------------------------------------------- SHA-256 */
const SHA256 = (() => {
  const K = new Uint32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ]);
  const rotr = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0;
  function hash(bytes) {
    const l = bytes.length;
    const padded = new Uint8Array(Math.ceil((l + 9) / 64) * 64);
    padded.set(bytes);
    padded[l] = 0x80;
    const dv = new DataView(padded.buffer);
    const bitLen = l * 8;
    dv.setUint32(padded.length - 4, bitLen >>> 0, false);
    dv.setUint32(padded.length - 8, Math.floor(bitLen / 4294967296), false);
    const H = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
    const w = new Uint32Array(64);
    for (let off = 0; off < padded.length; off += 64) {
      for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
      for (let i = 16; i < 64; i++) {
        const x = w[i - 15], y = w[i - 2];
        const s0 = (rotr(x, 7) ^ rotr(x, 18) ^ (x >>> 3)) >>> 0;
        const s1 = (rotr(y, 17) ^ rotr(y, 19) ^ (y >>> 10)) >>> 0;
        w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
      }
      let a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
      for (let i = 0; i < 64; i++) {
        const S1 = (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) >>> 0;
        const ch = ((e & f) ^ (~e & g)) >>> 0;
        const t1 = (h + S1 + ch + K[i] + w[i]) >>> 0;
        const S0 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) >>> 0;
        const maj = ((a & b) ^ (a & c) ^ (b & c)) >>> 0;
        const t2 = (S0 + maj) >>> 0;
        h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
      }
      H[0] = (H[0] + a) >>> 0; H[1] = (H[1] + b) >>> 0; H[2] = (H[2] + c) >>> 0; H[3] = (H[3] + d) >>> 0;
      H[4] = (H[4] + e) >>> 0; H[5] = (H[5] + f) >>> 0; H[6] = (H[6] + g) >>> 0; H[7] = (H[7] + h) >>> 0;
    }
    const out = new Uint8Array(32);
    const odv = new DataView(out.buffer);
    for (let i = 0; i < 8; i++) odv.setUint32(i * 4, H[i], false);
    return out;
  }
  return { hash };
})();

function leadingZeroBits(digest) {
  let zeros = 0;
  for (const byte of digest) {
    if (byte === 0) { zeros += 8; continue; }
    zeros += 8 - byte.toString(2).length;
    break;
  }
  return zeros;
}

async function solvePoW(seed, bits, onProgress) {
  const enc = new TextEncoder();
  const prefix = enc.encode(seed + ":");
  const buf = new Uint8Array(prefix.length + 24);
  buf.set(prefix);
  const expected = Math.pow(2, bits);
  const t0 = Date.now();
  let nonce = 0;
  for (;;) {
    for (let i = 0; i < 20000; i++) {
      const nstr = String(nonce);
      const nb = enc.encode(nstr);
      buf.set(nb, prefix.length);
      const d = SHA256.hash(buf.subarray(0, prefix.length + nb.length));
      if (leadingZeroBits(d) >= bits) return nstr;
      nonce++;
    }
    if (onProgress) onProgress(Math.min(0.97, 1 - Math.pow(0.5, nonce / expected)));
    await new Promise((r) => setTimeout(r, 0));
    if (Date.now() - t0 > 180000) throw new Error("Proof-of-work timed out. Please retry.");
  }
}

/* ---------------------------------------------------------------- charts */
function drawChart(canvas, series, opts) {
  opts = opts || {};
  const gridColor = cssVar("--border", "#232833");
  const labelColor = cssVar("--fg-dim", "#8b93a3");
  const box = canvas.parentElement.getBoundingClientRect();
  if (box.width < 10) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * dpr);
  canvas.height = Math.round(box.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = box.width, H = box.height;
  ctx.clearRect(0, 0, W, H);

  let tmin = Infinity, tmax = -Infinity, vmax = 0;
  for (const s of series) for (const p of s.points) {
    if (p[1] === null || p[1] === undefined) continue;
    if (p[0] < tmin) tmin = p[0];
    if (p[0] > tmax) tmax = p[0];
    if (p[1] > vmax) vmax = p[1];
  }
  ctx.font = "10px system-ui, sans-serif";
  if (!isFinite(tmin)) {
    ctx.fillStyle = labelColor;
    ctx.fillText("no data yet", W / 2 - 26, H / 2);
    return;
  }
  if (opts.minSpan) tmin = Math.min(tmin, tmax - opts.minSpan);
  if (tmax - tmin < 1) tmax = tmin + 1;
  vmax = opts.max !== undefined ? opts.max : (vmax <= 0 ? 1 : vmax * 1.12);
  const padL = 36, padR = 8, padT = 8, padB = 16;
  const x = (t) => padL + ((t - tmin) / (tmax - tmin)) * (W - padL - padR);
  const y = (v) => H - padB - (v / vmax) * (H - padT - padB);

  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = (vmax * i) / 4;
    const yy = y(v);
    ctx.strokeStyle = gridColor;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(W - padR, yy); ctx.stroke();
    ctx.fillStyle = labelColor;
    ctx.fillText(v >= 100 ? fmtNum(v, 0) : fmtNum(v, 1), 2, yy + 3);
  }
  ctx.fillStyle = labelColor;
  ctx.fillText(fmtClock(tmin), padL, H - 4);
  const endLabel = fmtClock(tmax);
  ctx.fillText(endLabel, W - padR - ctx.measureText(endLabel).width, H - 4);

  const areaFill = series.length === 1;
  series.forEach((s, si) => {
    const color = s.color || pal(si);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    let run = [];
    const flush = () => {
      if (run.length >= 2) {
        if (areaFill) {
          const g = ctx.createLinearGradient(0, padT, 0, H - padB);
          g.addColorStop(0, hexA(color, 0.24));
          g.addColorStop(1, hexA(color, 0));
          ctx.beginPath();
          ctx.moveTo(run[0][0], H - padB);
          for (const pt of run) ctx.lineTo(pt[0], pt[1]);
          ctx.lineTo(run[run.length - 1][0], H - padB);
          ctx.closePath();
          ctx.fillStyle = g;
          ctx.fill();
        }
        ctx.beginPath();
        ctx.moveTo(run[0][0], run[0][1]);
        for (let i = 1; i < run.length; i++) ctx.lineTo(run[i][0], run[i][1]);
        ctx.stroke();
      }
      run = [];
    };
    for (const p of s.points) {
      if (p[1] === null || p[1] === undefined) { flush(); continue; }
      run.push([x(p[0]), y(Math.max(0, p[1]))]);
    }
    flush();
  });

  if (series.length > 1) {
    let lx = padL + 4;
    ctx.font = "10px system-ui, sans-serif";
    series.forEach((s, si) => {
      const label = s.label || "";
      if (!label) return;
      ctx.fillStyle = s.color || pal(si);
      ctx.fillRect(lx, padT + 1, 8, 3);
      ctx.fillStyle = labelColor;
      ctx.fillText(label, lx + 11, padT + 6);
      lx += 11 + ctx.measureText(label).width + 12;
    });
  }
}

/* ---------------------------------------------------------------- state */
let samples = [];
let lastTs = 0;
let info = null;
let formShownAt = Date.now();
let polling = false;

function pushSamples(list) {
  for (const s of list) {
    if (s.ts > lastTs) lastTs = s.ts;
    samples.push(s);
  }
  if (samples.length > 4000) samples = samples.slice(samples.length - 4000);
}

function points(getter) {
  const out = [];
  for (const s of samples) {
    const v = getter(s);
    out.push([s.ts, v === undefined ? null : v]);
  }
  return out;
}

function setStatus(state, text) {
  const dot = $("status-dot");
  dot.className = "dot " + state;
  $("status-text").textContent = text;
}

function renderTiles(cur, totals, uptime) {
  if (!cur) return;
  const slots = cur.slots || 0;
  $("t-slots").textContent = `${cur.busy} / ${slots}`;
  const s2 = $("t-slots2");
  if (s2) { s2.textContent = `${cur.busy} / ${slots}`; s2.className = "value " + (slots > 0 && cur.busy >= slots ? "warn" : "ok"); }
  $("t-slots-sub").textContent = `${Math.max(0, slots - cur.busy)} free`;
  setMeter("slots-bar", slots > 0 ? (cur.busy / slots) * 100 : 0);
  $("t-queue").textContent = String(cur.queue);
  $("t-queue-sub").textContent = cur.queue > 0
    ? `${cur.queue} waiting in queue`
    : "no queue — jump right in";
  $("t-wait").textContent = cur.wait_avg > 0 ? `avg wait ${fmtNum(cur.wait_avg, 1)} s` : "no wait";
  $("t-gen").textContent = fmtNum(cur.gen_tps, 1);
  $("t-prefill").textContent = fmtNum(cur.prefill_tps, 0);
  $("t-cpu").textContent = fmtNum(cur.cpu, 0) + "%";
  setMeter("m-cpu", cur.cpu);
  $("t-ram-sub").textContent = fmtNum(cur.ram, 0) + "%";
  setMeter("m-ram", cur.ram);
  const gpuAvg = cur.gpus && cur.gpus.length
    ? cur.gpus.reduce((a, g) => a + g.util, 0) / cur.gpus.length : null;
  $("n-gpu").textContent = gpuAvg === null ? "n/a" : fmtNum(gpuAvg, 0) + "%";
  setMeter("m-gpu", gpuAvg);
  $("t-rpm").textContent = `${cur.rpm} req/min`;
  const rpm2 = $("t-rpm2");
  if (rpm2) rpm2.textContent = String(cur.rpm);
  $("t-total-sub").textContent = `${(totals.gen_tokens || 0).toLocaleString()} tokens served`;
  $("t-uptime").textContent = "up " + fmtUptime(uptime);
  const acc = $("t-accept");
  if (acc) acc.textContent = cur.accept !== null && cur.accept !== undefined ? fmtNum(cur.accept, 0) + "%" : "–";
  $("t-accept-sub").textContent = "speculative decoding";
  if (cur.kv_free !== null && cur.kv_free !== undefined) {
    setMeter("kv-bar", 100 - cur.kv_free);
    $("n-kv").textContent = `memory ${fmtNum(100 - cur.kv_free, 0)}% used`;
  }
  setStatus(cur.loaded ? "ok" : "bad", cur.loaded ? "Online — ready to chat" : "Model loading…");
}

function renderCharts() {
  const cur = samples.length ? samples[samples.length - 1] : null;
  const gpuCount = cur && cur.gpus ? cur.gpus.length : 0;
  const gpuSeries = [], vramSeries = [];
  for (let i = 0; i < gpuCount; i++) {
    gpuSeries.push({ label: "GPU" + i, color: pal(i), points: points((s) => s.gpus && s.gpus[i] ? s.gpus[i].util : null) });
    vramSeries.push({ label: "GPU" + i, color: pal(i), points: points((s) => s.gpus && s.gpus[i] ? s.gpus[i].vu / 1024 : null) });
  }
  drawChart($("c-use"), [
    { label: "req/min", color: pal(0), points: points((s) => s.rpm) },
    { label: "busy slots", color: pal(2), points: points((s) => s.busy) },
  ], { minSpan: 300 });
  drawChart($("c-gen"), [{ color: pal(0), points: points((s) => s.gen_tps) }], { minSpan: 300 });
  drawChart($("c-cpu"), [
    { label: "CPU", color: pal(0), points: points((s) => s.cpu) },
    { label: "RAM", color: pal(1), points: points((s) => s.ram) },
  ], { max: 100, minSpan: 300 });
  drawChart($("c-gpu"), gpuSeries.length ? gpuSeries : [{ points: [] }], { max: 100, minSpan: 300 });
  drawChart($("c-vram"), vramSeries.length ? vramSeries : [{ points: [] }], { minSpan: 300 });
  drawChart($("c-prefill"), [{ color: pal(1), points: points((s) => s.prefill_tps) }], { minSpan: 300 });
  drawChart($("c-kv"), [{ color: pal(2), points: points((s) => s.kv_free) }], { max: 100, minSpan: 300 });
  const coldV2 = !!(cur && cur.cold_v2);
  drawChart($("c-cold"), coldV2 ? [
    { label: "HDD store (K/V)", color: pal(3), points: points((s) => s.disk_cache) },
  ] : [
    { label: "RAM tier", color: pal(0), points: points((s) => s.ram_cache) },
    { label: "Disk tier", color: pal(3), points: points((s) => s.disk_cache) },
  ], { max: 100, minSpan: 300 });

  if (cur) {
    $("n-use").textContent = `${cur.rpm} req/min · ${cur.busy} busy`;
    $("n-gen").textContent = fmtNum(cur.gen_tps, 1) + " tok/s";
    $("n-cpu").textContent = `CPU ${fmtNum(cur.cpu, 0)}% · RAM ${fmtNum(cur.ram, 0)}%`;
    const gpuTxt = cur.gpus ? cur.gpus.map((g) => `${fmtNum(g.util, 0)}%`).join(" · ") : "n/a";
    $("n-gpu2").textContent = gpuTxt;
    $("n-vram").textContent = cur.gpus ? cur.gpus.map((g) => fmtNum(g.vu / 1024, 1)).join(" · ") + " GB" : "n/a";
    $("n-prefill").textContent = fmtNum(cur.prefill_tps, 0) + " tok/s";
    const kvTxt = cur.kv_free === null ? "n/a" : fmtNum(cur.kv_free, 1) + "% free";
    $("n-kv2").textContent = kvTxt;
    const cold = [];
    if (!coldV2 && cur.ram_cache !== null) cold.push(`RAM ${fmtNum(cur.ram_cache, 1)}%` + (cur.ram_cache_mb ? ` (${fmtNum(cur.ram_cache_mb[0], 0)}/${fmtNum(cur.ram_cache_mb[1], 0)} MB)` : ""));
    if (cur.disk_cache !== null) cold.push(`${coldV2 ? "HDD" : "Disk"} ${fmtNum(cur.disk_cache, 1)}%` + (cur.disk_cache_mb ? ` (${fmtNum(cur.disk_cache_mb[0], 0)}/${fmtNum(cur.disk_cache_mb[1], 0)} MB)` : ""));
    $("n-cold").textContent = cold.length ? cold.join(" · ") : "offload disabled";
  }
}

async function pollStats(initial) {
  if (polling) return;
  polling = true;
  try {
    const url = initial || !lastTs ? "/v1/web/stats" : `/v1/web/stats?since=${encodeURIComponent(lastTs)}`;
    const data = await api(url);
    pushSamples(data.history || []);
    renderTiles(data.current, data.totals || {}, data.uptime_s);
    renderCharts();
  } catch (e) {
    if (e.status === 404) {
      $("stats-section").hidden = true;
      $("health-strip").hidden = true;
      return;
    }
    setStatus("bad", "Server unreachable");
    $("stats-note").textContent = "Statistics temporarily unavailable: " + e.message;
  } finally {
    polling = false;
  }
}

/* ---------------------------------------------------------------- info */
function featureCard(icon, title, desc, off) {
  const card = el("div", "card feature" + (off ? " off" : ""));
  card.appendChild(el("div", "icon", icon));
  const body = el("div");
  body.appendChild(el("div", "f-title", title));
  body.appendChild(el("div", "f-desc", desc));
  card.appendChild(body);
  return card;
}

function renderInfo(d) {
  info = d;
  document.title = d.page.title || "TabbyAPI";
  $("page-title").textContent = d.page.title || "TabbyAPI";
  $("brand-name").textContent = d.page.title || "TabbyAPI";
  $("page-tagline").textContent = d.page.tagline || "";
  if (d.page.accent_color) {
    document.documentElement.style.setProperty("--accent", d.page.accent_color);
    const fg = accentFg(d.page.accent_color);
    if (fg) document.documentElement.style.setProperty("--accent-fg", fg);
  }

  // Configurable background scene (web.background_video / web.background_poster).
  const scene = document.querySelector(".bg-scene");
  const bgVideo = $("bg-video");
  if (scene && bgVideo) {
    const poster = ((d.page.background_poster || "").trim() || "/web/static/bg/readyart-poster.webp").replace(/"/g, '\\"');
    scene.style.setProperty("--bg-poster", `url("${poster}")`);
    bgVideo.poster = poster;
    const v = (d.page.background_video || "").trim();
    if (v.toLowerCase() === "off") {
      bgVideo.pause();
      bgVideo.hidden = true;
      scene.style.background = "var(--bg-poster) center / cover no-repeat";
    } else {
      scene.style.background = "";
      const src = v || "/web/static/bg/readyart-bg.mp4";
      const source = bgVideo.querySelector("source");
      if (source.getAttribute("src") !== src) {
        source.setAttribute("src", src);
        bgVideo.load();
        bgVideo.play().catch(() => {});
      }
    }
  }

  // Configurable logo (web.logo) — header brand + favicon.
  if (d.page.logo) {
    const logo = $("brand-logo");
    if (logo) logo.src = d.page.logo;
    const fav = $("favicon");
    if (fav) fav.href = d.page.logo;
  }
  if (d.page.announcement) {
    $("announcement").textContent = d.page.announcement;
    $("announcement").hidden = false;
  }
  if (d.page.footer) $("footer-text").textContent = d.page.footer + " · ";

  // Hero model line + context
  const m = d.model;
  const hm = $("hero-model");
  hm.textContent = "";
  if (m.loaded) {
    hm.appendChild(document.createTextNode("Now serving "));
    hm.appendChild(el("strong", null, m.name));
    hm.appendChild(document.createTextNode(` · ${m.slots} concurrent conversations · OpenAI-compatible`));
    $("hero-ctx").textContent = fmtK(m.max_seq_len);
  } else {
    hm.appendChild(document.createTextNode("Model is loading — check back in a moment."));
    $("hero-ctx").textContent = "–";
  }

  // Discord links
  if (d.page.discord_url) {
    $("discord-link").href = d.page.discord_url;
    $("discord-link").hidden = false;
    $("discord-link2").href = d.page.discord_url;
  } else {
    $("discord-p").hidden = true;
  }

  // Feature cards
  const fg = $("feature-grid");
  fg.textContent = "";
  const a = d.api;
  fg.appendChild(featureCard("💬", "Chat completions",
    "Works with any OpenAI-compatible app or SDK — point it at /v1/chat/completions.", !a.chat_completions));
  fg.appendChild(featureCard("⌨️", a.text_completions ? "Text completions" : "Text completions off",
    a.text_completions ? "Raw prompt completion at /v1/completions." : "This server is chat-only — use chat completions.", !a.text_completions));
  fg.appendChild(featureCard("📚", "Very long memory",
    `${(m.max_seq_len || 0).toLocaleString()} tokens of context per conversation — whole documents, long roleplays.`));
  const aux = d.aux_models;
  fg.appendChild(featureCard("🧮", "Embeddings",
    aux.embeddings.loaded ? `${aux.embeddings.model} — semantic search & RAG. Per-key access: ask an admin.` : "Not loaded on this server.", !aux.embeddings.loaded));
  fg.appendChild(featureCard("🔍", "Reranking",
    aux.rerank.loaded ? `${aux.rerank.model} — sharpen search results. Per-key access: ask an admin.` : "Not loaded on this server.", !aux.rerank.loaded));
  fg.appendChild(featureCard("🖼️", "Vision (images)",
    aux.vision.loaded ? "Send images in chat. Per-key access: ask an admin." : "Not loaded on this server.", !aux.vision.loaded));
  const ttsOn = !!(aux.tts && aux.tts.loaded);
  const comfyOn = !!(aux.comfyui && aux.comfyui.loaded);
  fg.appendChild(featureCard("🗣️", "Text-to-speech",
    ttsOn ? `Natural speech at /v1/audio/speech — default voice “${aux.tts.default_voice}”, more via /v1/audio/voices. Per-key access: ask an admin.` : "Not available on this server.", !ttsOn));
  fg.appendChild(featureCard("🎨", "Image generation (ComfyUI)",
    comfyOn ? "Run ComfyUI workflows via /v1/comfyui — prompts and images stay private to your key. Per-key access: ask an admin." : "Not available on this server.", !comfyOn));
  fg.appendChild(featureCard("🧩", "Structured output",
    "JSON schema, regex or grammar constraints — reliable machine-readable replies."));
  if (a.prompt_cache_v2) fg.appendChild(featureCard("💾", "Persistent conversation memory",
    "Cached conversations survive restarts and reboots — lookup metadata on SSD, K/V on a fast HDD array (no RAM cache). Continuing a chat skips re-processing."));
  if (a.tool_format) fg.appendChild(featureCard("🛠️", "Tool calling", `Function/tool use with the ${a.tool_format} format.`));
  fg.appendChild(featureCard("🤖", "Built-in chat — roleplay & assistant",
    "Two modes at /chat: story roleplay with characters and lorebooks, plus an assistant for general questions, code and agentic tasks. Installable as an app on Android and iOS (PWA)."));
  if (a.mcp) fg.appendChild(featureCard("🔌", "MCP servers",
    "Connect your own MCP servers in the chat assistant — their tools become callable by the model (Open Terminal, file systems, APIs…). Per-key access: ask an admin."));

  // Friendly policies
  const pf = $("policy-friendly");
  pf.textContent = "";
  const p = d.policies;
  const li = (text) => pf.appendChild(el("li", null, text));
  if (p.reasoning_budget_tokens > 0) {
    li(`The model thinks before it answers — up to ${p.reasoning_budget_tokens.toLocaleString()} tokens of reasoning, then it replies.`);
  }
  if (p.regex_rule_count > 0) {
    li(`${p.regex_rule_count} text-quality rules keep replies natural — they block cliché phrasing like “not X, but Y”.`);
  }
  if (p.priority_queue) li("Short prompts are scheduled first, so quick questions stay quick even when the server is busy.");
  li("All slots busy? You'll get a polite “retry after” response (HTTP 429) — just try again in a few seconds.");
  const kl = p.key_limits_defaults || {};
  if (Object.keys(kl).length) {
    const parts = Object.entries(kl).map(([k, v]) => `${k.replace(/_/g, " ")}: ${v.toLocaleString()}`);
    li(`Fair-use limits per key (${parts.join(", ")}). Cached conversation history doesn't count against token budgets — continuing a chat is cheap.`);
  } else {
    li("Be nice: cached conversation history is free, so continuing a chat costs far less than starting over.");
  }
  if (d.page.unused_key_days > 0) li(`Keys unused for ${d.page.unused_key_days} days are removed automatically — claim a fresh one any time.`);
  li("Your conversations are private: prompt caches are isolated per API key automatically.");

  $("expiry-note").textContent = d.page.unused_key_days > 0
    ? `Unused keys are removed after ${d.page.unused_key_days} days.`
    : "";

  // ---- technical details (collapsed) ----
  const mk = $("model-kv");
  mk.textContent = "";
  if (!m.loaded) {
    kvRow(mk, "Status", badge(false, "", "No model loaded"));
  } else {
    kvRow(mk, "Model", m.name);
    kvRow(mk, "Context per slot", m.max_seq_len ? m.max_seq_len.toLocaleString() + " tokens" : "–");
    kvRow(mk, "Slots (max batch)", m.slots);
    kvRow(mk, "KV cache K / V", `${d.kv_cache.k} / ${d.kv_cache.v}`);
    kvRow(mk, "SWA-layer KV", d.kv_cache.swa);
    if (m.cache_mode) kvRow(mk, "Cache mode", m.cache_mode);
    if (m.tp_backend) kvRow(mk, "Tensor parallel", m.tp_backend);
    if (m.draft) kvRow(mk, "Draft model", `${m.draft.name}${m.draft.mode ? " (" + m.draft.mode + ")" : ""}`);
  }

  const pk = $("policy-kv");
  pk.textContent = "";
  kvRow(pk, "Priority queue", badge(p.priority_queue, "enabled", "disabled (FIFO)"));
  kvRow(pk, "Prompt preemption", badge(p.prompt_preempt, "enabled", "disabled"));
  kvRow(pk, "Full re-prefill cap", p.max_reprocess_tokens > 0
    ? p.max_reprocess_tokens.toLocaleString() + " tokens (longer from-scratch prompts rejected)"
    : "no cap");
  kvRow(pk, "Reasoning budget", p.reasoning_budget_tokens > 0
    ? p.reasoning_budget_tokens.toLocaleString() + " thought tokens, then the answer is forced"
    : "off");
  kvRow(pk, "When all slots are full", a.full_behavior);
  if (Object.keys(kl).length) {
    kvRow(pk, "Per-key limits (defaults)", Object.entries(kl).map(([k, v]) => `${k.replace(/_/g, " ")}: ${v.toLocaleString()}`).join(" · "));
  }
  $("regex-count").textContent = `(${p.regex_rule_count} active)`;
  const rl = $("regex-list");
  rl.textContent = "";
  if (!p.regex_rules.length) rl.appendChild(el("li", "dim", "No text-filter rules active."));
  for (const r of p.regex_rules) rl.appendChild(el("li", null, r));

  const ak = $("api-kv");
  ak.textContent = "";
  kvRow(ak, "Chat completions", badge(a.chat_completions, "/v1/chat/completions", "disabled"));
  kvRow(ak, "Text completions", a.text_completions ? badge(true, "/v1/completions", "") : badge(false, "", "disabled — chat only"));
  if (a.kobold) kvRow(ak, "Kobold API", badge(true, "enabled", ""));
  if (a.tts) kvRow(ak, "Text-to-speech", badge(true, "/v1/audio/speech · /v1/audio/voices", ""));
  if (a.comfyui) kvRow(ak, "ComfyUI", badge(true, "/v1/comfyui/* (workflow API + websocket)", ""));
  kvRow(ak, "Structured output", a.structured_output.join(", "));
  if (a.tool_format) kvRow(ak, "Tool calling", a.tool_format + " format");
  kvRow(ak, "Logprobs", a.logprobs);
  kvRow(ak, "Prompt cache", a.prompt_cache);
  kvRow(ak, "cache_salt", a.cache_salt.note);
  kvRow(ak, "Per-request overrides", a.per_request_overrides.join(", "));

  const sm = $("samplers");
  sm.textContent = "";
  for (const g of a.samplers) {
    const row = el("div", "sampler-row");
    row.appendChild(el("div", null, g.name));
    row.appendChild(el("div", "params", g.params));
    sm.appendChild(row);
  }
  $("preset-note").textContent = a.sampler_override_preset
    ? `Sampler override preset active: ${a.sampler_override_preset} (its defaults apply unless a request overrides them).`
    : "No sampler override preset active; requests use their own parameters or model defaults.";

  const ax = $("aux-models");
  ax.textContent = "";
  for (const [key, label] of [["embeddings", "Embeddings"], ["rerank", "Rerank"], ["vision", "Vision tower"], ["tts", "Text-to-speech"], ["comfyui", "ComfyUI"]]) {
    const a2 = d.aux_models[key];
    if (!a2) continue;
    const isProxy = key === "tts" || key === "comfyui";
    const card = el("div", "card");
    card.style.marginBottom = "10px";
    const head = el("h3");
    head.style.marginTop = "0";
    head.textContent = label + " ";
    head.appendChild(isProxy ? badge(a2.loaded, "enabled", "disabled") : badge(a2.loaded, "loaded", "not loaded"));
    card.appendChild(head);
    const kv = el("div", "kv");
    if (a2.loaded && a2.model) kvRow(kv, isProxy ? "Service" : "Model", a2.model);
    kvRow(kv, "Endpoint(s)", a2.endpoints.join(", "));
    if (key === "tts" && a2.loaded) {
      kvRow(kv, "Default voice", a2.default_voice);
      kvRow(kv, "Default model", a2.default_model);
      if (a2.voices && a2.voices.length) kvRow(kv, "Voices", a2.voices.join(", "));
    }
    if (key === "comfyui" && a2.loaded) {
      kvRow(kv, "Isolation", "Each key sees only its own prompts, queue items and output images.");
    }
    const lim = Object.entries(a2.limits || {})
      .filter(([, v]) => v !== null && v !== undefined && v !== 0)
      .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`);
    if (lim.length) kvRow(kv, "Limits", lim.join(" · "));
    card.appendChild(kv);
    ax.appendChild(card);
  }

  if (!d.page.registration_enabled) $("reg-card").hidden = true;
  if (!d.page.show_stats) {
    $("stats-section").hidden = true;
    $("health-strip").hidden = true;
  }
}

/* ---------------------------------------------------------------- registration */
function setMsg(node, text, ok) {
  node.textContent = text;
  node.className = "msg " + (ok ? "ok" : "err");
}

async function doRegister(ev) {
  ev.preventDefault();
  const btn = $("reg-submit");
  const msg = $("reg-msg");
  const prog = $("pow-progress");
  msg.textContent = "";
  const username = $("reg-user").value.trim();
  const contact = $("reg-contact").value.trim();
  const honeypot = $("reg-website").value;
  if (!username) { setMsg(msg, "Please enter a username.", false); return; }
  btn.disabled = true;
  try {
    setMsg(msg, "Requesting anti-bot challenge…", true);
    const ch = await api("/v1/web/register/challenge", { method: "POST" });
    prog.hidden = false;
    const bar = prog.firstElementChild;
    setMsg(msg, "Quick anti-bot check (a second or two)…", true);
    const nonce = await solvePoW(ch.seed, ch.bits, (p) => { bar.style.width = (p * 100).toFixed(0) + "%"; });
    bar.style.width = "100%";
    setMsg(msg, "Submitting…", true);
    const res = await api("/v1/web/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username, contact, challenge_id: ch.challenge_id, nonce,
        website: honeypot, fill_ms: Date.now() - formShownAt,
      }),
    });
    $("reg-form").hidden = true;
    prog.hidden = true;
    $("reg-id-box").textContent = "Request ID: " + res.id;
    $("reg-claim-box").textContent = "Claim token: " + res.claim_token;
    $("reg-result").hidden = false;
    $("reg-copy").onclick = () => copyText(`Request ID: ${res.id}\nClaim token: ${res.claim_token}`, $("reg-copy"));
    setMsg(msg, "Done! An admin will approve your request — then claim your key on the right.", true);
  } catch (e) {
    setMsg(msg, e.message, false);
  } finally {
    btn.disabled = false;
    prog.hidden = true;
  }
}

async function doClaim(ev) {
  ev.preventDefault();
  const msg = $("claim-msg");
  const id = $("claim-id").value.trim();
  const token = $("claim-token").value.trim();
  msg.textContent = "";
  $("claim-result").hidden = true;
  if (!id || !token) { setMsg(msg, "Enter both the request ID and the claim token.", false); return; }
  const btn = $("claim-btn");
  btn.disabled = true;
  try {
    const st = await api("/v1/web/register/status/" + encodeURIComponent(id));
    if (st.status === "pending") {
      setMsg(msg, "Still waiting for admin approval — check back in a bit!", false);
      return;
    }
    if (st.status === "denied") {
      setMsg(msg, "This request was denied. Ask in the Discord if you think that's a mistake.", false);
      return;
    }
    if (st.status === "claimed") {
      setMsg(msg, "This key was already claimed. Lost it? Ask an admin.", false);
      return;
    }
    const res = await api("/v1/web/register/claim", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, claim_token: token }),
    });
    $("claim-key-box").textContent = res.key;
    $("claim-result").hidden = false;
    $("claim-copy").onclick = () => copyText(res.key, $("claim-copy"));
    setMsg(msg, "You're in! Copy your key now — it's shown only once.", true);
  } catch (e) {
    setMsg(msg, e.message, false);
  } finally {
    btn.disabled = false;
  }
}

/* ---------------------------------------------------------------- community model switch */
const VOTE_KEY_STORAGE = "readyart.voteKey";
let voteResultSeen = 0;

function voteKey() { return sessionStorage.getItem(VOTE_KEY_STORAGE) || ""; }

async function voteApi(path, opts) {
  opts = opts || {};
  const headers = Object.assign({}, opts.headers);
  const k = voteKey();
  if (k) headers["Authorization"] = "Bearer " + k;
  if (opts.body) headers["Content-Type"] = "application/json";
  const resp = await fetch(path, Object.assign({}, opts, { headers }));
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const d = data && data.detail;
    throw new Error(typeof d === "string" ? d : `Request failed (${resp.status})`);
  }
  return data;
}

function fmtCountdown(s) {
  s = Math.max(0, Math.floor(s));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

function renderVote(v) {
  $("ms-current").textContent = v.current_model ? `· now serving: ${v.current_model}` : "· no model loaded";
  const sel = $("ms-model");
  const prev = sel.value;
  sel.textContent = "";
  const configured = new Set(v.configured || []);
  for (const m of v.models || []) {
    const ready = configured.has(m);
    const o = el("option", null, m + (m === v.current_model ? " (current)" : !ready ? " (not prepared)" : ""));
    o.value = m;
    if (m === v.current_model || !ready) o.disabled = true;
    sel.appendChild(o);
  }
  if (prev && [...sel.options].some((o) => o.value === prev && !o.disabled)) sel.value = prev;

  const hasKey = !!voteKey();
  $("ms-key-row").hidden = hasKey;
  $("ms-key-set").hidden = !hasKey;
  const you = v.you || {};
  const busy = !!v.switching || !!v.proposal;
  $("ms-propose").disabled = !v.enabled || busy || !hasKey || (you.cooldown_remaining || 0) > 0;
  const msg = $("ms-msg");
  if (!v.enabled) { msg.textContent = "Community switching is disabled on this server."; msg.className = "msg"; }
  else if ((you.cooldown_remaining || 0) > 0) { msg.textContent = `You can propose again in ${fmtCountdown(you.cooldown_remaining)}.`; msg.className = "msg"; }
  else if (!hasKey) { msg.textContent = "Add your API key above to propose a switch or vote."; msg.className = "msg"; }
  else if (!msg.classList.contains("err") && !msg.classList.contains("ok")) { msg.textContent = ""; }

  const banner = $("vote-banner");
  banner.textContent = "";
  banner.hidden = true;
  if (v.switching) {
    const s = v.switching;
    const prog = s.total ? ` (${s.loaded}/${s.total} modules)` : "";
    banner.hidden = false;
    banner.appendChild(el("span", "vb-text", `⏳ Switching to ${s.target} — ${s.phase}${prog}…`));
  } else if (v.proposal) {
    const p = v.proposal;
    banner.hidden = false;
    banner.appendChild(el("span", "vb-text",
      `🗳 Vote: switch to ${p.target}? ${p.yes}/${p.needed} yes · ${fmtCountdown(p.expires_in)} left · proposed by ${p.proposer}`));
    if (hasKey && you.eligible && !you.voted) {
      const yes = el("button", "small", "Yes");
      const no = el("button", "secondary small", "No");
      yes.addEventListener("click", () => castVote("yes"));
      no.addEventListener("click", () => castVote("no"));
      banner.appendChild(yes);
      banner.appendChild(no);
    } else if (you.voted) {
      banner.appendChild(el("span", "dim small", "You voted."));
    } else {
      banner.appendChild(el("span", "dim small",
        hasKey ? "Only users active when the vote opened can vote." : "Add your API key below to vote."));
    }
    banner.appendChild(el("span", "dim small", "Voters: " + (p.voters || []).join(", ")));
  } else if (v.last_result && v.last_result.at > voteResultSeen) {
    voteResultSeen = v.last_result.at;
    const r = v.last_result;
    let text;
    if (r.kind === "won") text = `✓ Vote passed — switched to ${r.target}.`;
    else if (r.kind === "admin") text = `✓ Admin switched to ${r.target}.`;
    else if (r.kind === "expired") text = `Vote for ${r.target} expired (not enough yes votes).`;
    else if (r.kind === "rejected") text = `Vote for ${r.target} rejected (majority unreachable).`;
    else if (r.kind === "cancelled") text = `Vote for ${r.target} cancelled by admin.`;
    else if (r.kind === "failed") text = `Switch to ${r.target} failed: ${r.error || "unknown error"}${r.rolled_back ? " — rolled back to the previous model." : ""}`;
    else text = `Model switch: ${r.kind} (${r.target}).`;
    banner.hidden = false;
    banner.appendChild(el("span", "vb-text", text));
  }
}

async function castVote(vote) {
  try {
    renderVote(await voteApi("/v1/web/vote/cast", { method: "POST", body: JSON.stringify({ vote }) }));
  } catch (e) {
    setMsg($("ms-msg"), e.message, false);
  }
}

async function doPropose() {
  const model = $("ms-model").value;
  if (!model) return;
  $("ms-propose").disabled = true;
  try {
    renderVote(await voteApi("/v1/web/vote/propose", { method: "POST", body: JSON.stringify({ model }) }));
    setMsg($("ms-msg"), "Proposal submitted.", true);
  } catch (e) {
    setMsg($("ms-msg"), e.message, false);
    pollVote();
  }
}

async function pollVote() {
  try { renderVote(await voteApi("/v1/web/vote")); } catch (e) { /* keep last state */ }
}

function wireVote() {
  $("ms-propose").addEventListener("click", doPropose);
  $("ms-key-save").addEventListener("click", () => {
    const k = $("ms-key").value.trim();
    if (!k) return;
    sessionStorage.setItem(VOTE_KEY_STORAGE, k);
    $("ms-key").value = "";
    pollVote();
  });
  $("ms-key-change").addEventListener("click", () => {
    sessionStorage.removeItem(VOTE_KEY_STORAGE);
    pollVote();
  });
  pollVote();
  setInterval(pollVote, 5000);
}

/* ---------------------------------------------------------------- boot */
async function boot() {
  formShownAt = Date.now();
  $("reg-form").addEventListener("submit", doRegister);
  $("claim-form").addEventListener("submit", doClaim);
  wireVote();
  try {
    const d = await api("/v1/web/info");
    renderInfo(d);
  } catch (e) {
    setStatus("bad", "Server unreachable");
    $("stats-note").textContent = "Could not load server info: " + e.message;
  }
  if (!info || info.page.show_stats) {
    await pollStats(true);
    setInterval(() => pollStats(false), 3000);
    window.addEventListener("resize", renderCharts);
    // Redraw detailed charts when the collapsed section is opened.
    $("details-stats").addEventListener("toggle", () => {
      if ($("details-stats").open) renderCharts();
    });
    // Chart colors follow the user-selected theme.
    document.addEventListener("themechange", renderCharts);
  }
}

boot();
