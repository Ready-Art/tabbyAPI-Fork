// Roleplay Chat — image generation (ComfyUI proxy), TTS playback queue,
// vision attachment downscale, SillyTavern-compatible PNG character cards.

import * as api from "./api.js?v=20270102b";
import { uid } from "./store.js?v=20270102b";

// ---------------------------------------------------------------- ComfyUI
// Workflow template shipped with the fork (Qwen Image 2.1 turbo). The client
// patches: 459:474 on_false (prompt; switch=false bypasses the rewriter),
// 459:451 unet_name, 459:456 width/height (literal values), 459:458 steps/seed.

export const COMFY_TEMPLATE = {
  "13": { inputs: { aspect_ratio: "1:1 (Square)", megapixels: 1, multiple: 8 }, class_type: "ResolutionSelector", _meta: { title: "Resolution Selector" } },
  "461": { inputs: { filename_prefix: "rpchat", format: "png", "format.bit_depth": "8-bit", "format.input_color_space": "sRGB", "format.channels": "auto", images: ["459:457", 0] }, class_type: "SaveImageAdvanced", _meta: { title: "Save Image (Advanced)" } },
  "459:451": { inputs: { unet_name: "qwen_image_2.1_turbo_int8_convrot.safetensors", weight_dtype: "default" }, class_type: "UNETLoader", _meta: { title: "Load Diffusion Model" } },
  "459:452": { inputs: { prompt: ["459:472", 0], negative_prompt: "", resolution: 1024, clip: ["459:453", 0] }, class_type: "TextEncodeQwenImage21", _meta: { title: "Text Encode Qwen Image 2.1" } },
  "459:453": { inputs: { clip_name: "qwen3vl_8b_int8_convrot.safetensors", type: "qwen_image", device: "default" }, class_type: "CLIPLoader", _meta: { title: "Load CLIP" } },
  "459:454": { inputs: { vae_name: "qwen_image_2.1_vae_bf16.safetensors" }, class_type: "VAELoader", _meta: { title: "Load VAE" } },
  "459:456": { inputs: { width: 1024, height: 1024, batch_size: 1 }, class_type: "EmptyLatentImage", _meta: { title: "Empty Latent Image" } },
  "459:457": { inputs: { samples: ["459:458", 0], vae: ["459:454", 0] }, class_type: "VAEDecode", _meta: { title: "VAE Decode" } },
  "459:458": { inputs: { seed: 0, steps: 8, cfg: 1, sampler_name: "euler", scheduler: "simple", denoise: 1, model: ["459:480", 0], positive: ["459:452", 0], negative: ["459:452", 1], latent_image: ["459:456", 0] }, class_type: "KSampler", _meta: { title: "KSampler" } },
  "459:472": { inputs: { source: ["459:474", 0] }, class_type: "PreviewAny", _meta: { title: "Preview as Text" } },
  "459:474": { inputs: { switch: false, on_false: "", on_true: ["459:471", 0] }, class_type: "ComfySwitchNode", _meta: { title: "If/Else Switch" } },
  "459:471": { inputs: { prompt: "", max_length: 4096, sampling_mode: "on", "sampling_mode.temperature": 1, "sampling_mode.top_k": 20, "sampling_mode.top_p": 0.95, "sampling_mode.min_p": 0, "sampling_mode.repetition_penalty": 1, "sampling_mode.presence_penalty": 1.5, "sampling_mode.seed": 0, thinking: false, use_default_template: true, mtp: "auto", clip: ["459:473", 0], system_prompt: ["459:475", 0] }, class_type: "TextGenerateV2", _meta: { title: "Generate Text" } },
  "459:473": { inputs: { clip_name: "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors", type: "stable_diffusion", device: "default" }, class_type: "CLIPLoader", _meta: { title: "Load CLIP" } },
  "459:475": { inputs: { value: "Image prompt rewriter (unused when the switch is false)." }, class_type: "PrimitiveStringMultiline", _meta: { title: "Text (System Prompt)" } },
  "459:480": { inputs: { device: "auto", dtype: "default", model: ["459:451", 0] }, class_type: "QwenImage21Cache", _meta: { title: "Qwen Image 2.1 Cache" } },
};

export const IMAGE_PRESETS = {
  portrait: { width: 832, height: 1216, label: "Portrait 2:3" },
  scene: { width: 1216, height: 832, label: "Scene 3:2" },
  background: { width: 1344, height: 768, label: "Background 16:9" },
};

// Generation style modes. "lineart" is the default (user-ordered); the
// directive is appended to EVERY image prompt (portraits, scenes,
// backgrounds, avatars, per-reply images). "illustration" = the original
// full-color behavior (no directive).
export const IMAGE_STYLES = {
  lineart: "Style: black-and-white line art, clean confident ink linework, cross-hatching for depth, no color, no grayscale wash, plain white background.",
  illustration: "",
};

export function applyImageStyle(prompt, style) {
  const suffix = IMAGE_STYLES[style] || "";
  return suffix ? prompt + " " + suffix : prompt;
}

export function buildWorkflow({ prompt, model, width, height, steps, seed }) {
  const wf = JSON.parse(JSON.stringify(COMFY_TEMPLATE));
  wf["459:474"].inputs.switch = false;
  wf["459:474"].inputs.on_false = prompt;
  if (model) wf["459:451"].inputs.unet_name = model;
  wf["459:456"].inputs.width = width;
  wf["459:456"].inputs.height = height;
  wf["459:458"].inputs.steps = steps;
  wf["459:458"].inputs.seed = seed;
  return wf;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- RunPod
// Browser-direct RunPod Serverless image generation. The API key lives in
// THIS browser (localStorage, never sent to the TabbyAPI server) and the
// prompt goes straight from the browser to api.runpod.ai — independent of
// the chat text endpoint, so it also works while BeaverNet / a Custom API
// is the active text endpoint. Submit via POST /run, then poll
// GET /status/{id} until COMPLETED. Works with any endpoint id that takes
// the wan-2-6-t2i style input shape.

export const RUNPOD_BASE = "https://api.runpod.ai/v2";

function _b64ToBlob(b64, type = "image/png") {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type });
}

// Extract the first image from a RunPod job output of unknown exact shape:
// data-URL, bare base64, URL, or nested {image|output|images:[...]}.
async function _runpodOutputToBlob(output) {
  const candidates = [];
  const collect = (v) => {
    if (typeof v === "string") candidates.push(v);
    else if (Array.isArray(v)) v.forEach(collect);
    else if (v && typeof v === "object") {
      for (const k of ["image", "output", "images", "data", "base64", "url", "image_url"])
        if (v[k] !== undefined) collect(v[k]);
    }
  };
  collect(output);
  for (const c of candidates) {
    if (c.startsWith("data:image/")) {
      const [head, b64] = c.split(",", 2);
      return _b64ToBlob(b64, (head.match(/data:(image\/[a-z0-9.+-]+)/i) || [])[1] || "image/png");
    }
    if (/^https?:\/\//.test(c)) {
      const r = await fetch(c);
      if (!r.ok) throw new Error("RunPod image download failed (HTTP " + r.status + ").");
      return await r.blob();
    }
    if (/^[A-Za-z0-9+/=\r\n]{100,}$/.test(c)) return _b64ToBlob(c.replace(/\s/g, ""));
  }
  throw new Error("RunPod job completed without a usable image in its output.");
}

export async function generateRunPodImage(opts, onStatus, signal, cfg) {
  if (!cfg || !cfg.apiKey) throw new Error("RunPod API key not set — add it in the Images panel.");
  const endpoint = (cfg.endpointId || "wan-2-6-t2i").trim() || "wan-2-6-t2i";
  const headers = { "Content-Type": "application/json", Authorization: "Bearer " + cfg.apiKey };
  const input = {
    prompt: opts.prompt,
    size: `${opts.width || 1024}*${opts.height || 1024}`,
    seed: typeof opts.seed === "number" && opts.seed >= 0 ? opts.seed : -1,
    enable_safety_checker: cfg.safety !== false,
  };
  onStatus && onStatus("RunPod: submitting");
  const sub = await fetch(`${RUNPOD_BASE}/${encodeURIComponent(endpoint)}/run`, {
    method: "POST", headers, body: JSON.stringify({ input }), signal,
  });
  if (!sub.ok) throw new Error("RunPod submit failed (HTTP " + sub.status + "). Check the API key / endpoint id.");
  const job = await sub.json();
  if (!job.id) throw new Error("RunPod returned no job id.");
  onStatus && onStatus("RunPod: generating");
  const deadline = Date.now() + 10 * 60 * 1000;
  for (;;) {
    if (signal && signal.aborted) throw new DOMException("Aborted", "AbortError");
    if (Date.now() > deadline) throw new Error("RunPod image generation timed out (10 min).");
    await sleep(2000);
    const st = await fetch(`${RUNPOD_BASE}/${encodeURIComponent(endpoint)}/status/${encodeURIComponent(job.id)}`, { headers, signal });
    if (!st.ok) throw new Error("RunPod status failed (HTTP " + st.status + ").");
    const data = await st.json();
    if (data.status === "COMPLETED") {
      onStatus && onStatus("RunPod: downloading");
      return await _runpodOutputToBlob(data.output);
    }
    if (data.status === "FAILED") throw new Error("RunPod job failed: " + (data.error || "unknown error"));
    if (data.status === "CANCELLED") throw new Error("RunPod job was cancelled.");
    // IN_QUEUE / IN_PROGRESS: keep polling.
  }
}

// One image at a time (server GPU is shared). Returns the image Blob.
// backend: "comfyui" (local TabbyAPI proxy) or "runpod" (browser-direct,
// key from runpodCfg). "none" is rejected by the caller.
export async function generateImage(opts, onStatus, signal, backend = "comfyui", runpodCfg = null) {
  if (backend === "runpod") return generateRunPodImage(opts, onStatus, signal, runpodCfg);
  return generateComfyImage(opts, onStatus, signal);
}

async function generateComfyImage(opts, onStatus, signal) {
  const clientId = uid();
  const wf = buildWorkflow(opts);
  onStatus && onStatus("queued");
  const sub = await api.comfySubmit(wf, clientId);
  const promptId = sub.prompt_id;
  if (!promptId) throw new Error("ComfyUI returned no prompt_id.");
  onStatus && onStatus("generating");
  const deadline = Date.now() + 10 * 60 * 1000;
  for (;;) {
    if (signal && signal.aborted) throw new DOMException("Aborted", "AbortError");
    if (Date.now() > deadline) throw new Error("Image generation timed out (10 min).");
    await sleep(2000);
    let hist;
    try {
      hist = await api.comfyHistory(promptId);
    } catch (e) {
      if (e.status === 404) continue; // not finished yet
      throw e;
    }
    const entry = hist && hist[promptId];
    if (!entry) continue;
    if (entry.status && entry.status.status_str === "error") {
      throw new Error("ComfyUI reported an error for this prompt.");
    }
    const outputs = entry.outputs || {};
    for (const node of Object.values(outputs)) {
      if (node.images && node.images.length) {
        const img = node.images[0];
        onStatus && onStatus("downloading");
        return await api.comfyView(img.filename, img.subfolder, img.type);
      }
    }
    if (entry.status && entry.status.completed) {
      throw new Error("ComfyUI finished without an output image.");
    }
  }
}

// ---------------------------------------------------------------- TTS queue

const ttsQueue = [];
let ttsAudio = null;
let ttsPlaying = false;
let ttsOnEnd = null;

export function ttsEnqueue(blob, onEnd) {
  ttsQueue.push({ url: URL.createObjectURL(blob), onEnd });
  if (!ttsPlaying) ttsNext();
}

function ttsNext() {
  const item = ttsQueue.shift();
  if (!item) {
    ttsPlaying = false;
    ttsOnEnd = null;
    return;
  }
  ttsPlaying = true;
  ttsOnEnd = item.onEnd || null;
  ttsAudio = new Audio(item.url);
  const done = () => {
    URL.revokeObjectURL(item.url);
    if (item.onEnd) item.onEnd();
    ttsNext();
  };
  ttsAudio.onended = done;
  ttsAudio.onerror = done;
  ttsAudio.play().catch(done);
}

export function ttsStop() {
  // Drain queued items' callbacks so awaiting callers never hang.
  while (ttsQueue.length) {
    const item = ttsQueue.shift();
    URL.revokeObjectURL(item.url);
    if (item.onEnd) item.onEnd();
  }
  if (ttsAudio) {
    ttsAudio.pause();
    ttsAudio = null;
  }
  ttsPlaying = false;
  if (ttsOnEnd) ttsOnEnd();
  ttsOnEnd = null;
}

export const ttsBusy = () => ttsPlaying || ttsQueue.length > 0;

// ---------------------------------------------------------------- vision

export async function downscaleImage(file, maxDim = 1024, quality = 0.85) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, maxDim / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * scale));
  const h = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  canvas.getContext("2d").drawImage(bitmap, 0, 0, w, h);
  bitmap.close && bitmap.close();
  return canvas.toDataURL("image/jpeg", quality);
}

// ---------------------------------------------------------------- PNG cards
// SillyTavern spec: PNG with a tEXt chunk, keyword "chara", value =
// base64(UTF-8 JSON of the character card). Import accepts chara and ccv3.

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function utf8ToB64(text) {
  const bytes = new TextEncoder().encode(text);
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

function b64ToUtf8(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

export function pngInsertText(pngBytes, keyword, text) {
  const payload = new TextEncoder().encode(keyword + "\0" + text);
  const chunk = new Uint8Array(12 + payload.length);
  const dv = new DataView(chunk.buffer);
  dv.setUint32(0, payload.length);
  chunk.set([0x74, 0x45, 0x58, 0x74], 4); // tEXt
  chunk.set(payload, 8);
  dv.setUint32(8 + payload.length, crc32(chunk.subarray(4, 8 + payload.length)));
  // Insert before IEND (last 12 bytes).
  const out = new Uint8Array(pngBytes.length + chunk.length);
  out.set(pngBytes.subarray(0, pngBytes.length - 12), 0);
  out.set(chunk, pngBytes.length - 12);
  out.set(pngBytes.subarray(pngBytes.length - 12), pngBytes.length - 12 + chunk.length);
  return out;
}

export function pngExtractText(pngBytes) {
  const dv = new DataView(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength);
  let off = 8;
  const found = {};
  while (off + 8 <= pngBytes.length) {
    const len = dv.getUint32(off);
    const type = String.fromCharCode(pngBytes[off + 4], pngBytes[off + 5], pngBytes[off + 6], pngBytes[off + 7]);
    if (type === "tEXt" || type === "iTXt") {
      const data = pngBytes.subarray(off + 8, off + 8 + len);
      const nul = data.indexOf(0);
      if (nul > 0) {
        const key = new TextDecoder().decode(data.subarray(0, nul));
        if (key === "chara" || key === "ccv3") {
          try {
            let value;
            if (type === "tEXt") value = new TextDecoder().decode(data.subarray(nul + 1));
            else {
              // iTXt: compression flag/method, language\0, translated\0, text
              let p = nul + 3;
              while (p < data.length && data[p] !== 0) p++;
              p++;
              while (p < data.length && data[p] !== 0) p++;
              p++;
              value = new TextDecoder().decode(data.subarray(p));
            }
            found[key] = JSON.parse(b64ToUtf8(value.trim()));
          } catch { /* not a valid card */ }
        }
      }
    }
    if (type === "IEND") break;
    off += 12 + len;
  }
  return found.ccv3 || found.chara || null;
}

export function characterToCardV2(c) {
  return {
    spec: "chara_card_v2",
    spec_version: "2.0",
    data: {
      name: c.name || "",
      description: c.description || "",
      personality: c.personality || "",
      scenario: c.scenario || "",
      first_mes: c.firstMessage || "",
      mes_example: c.exampleDialogue || "",
      creator_notes: c.innerPersonality ? "Inner personality: " + c.innerPersonality : "",
      system_prompt: "",
      post_history_instructions: "",
      alternate_greetings: [],
      tags: c.tags || [],
      creator: "Roleplay Chat (tabbyAPI-Fork)",
      character_version: "1.0",
      extensions: {
        rpchat: {
          innerPersonality: c.innerPersonality || "",
          personaBreakthrough: !!c.personaBreakthrough,
          backstory: c.backstory || "",
          speechStyle: c.speechStyle || "",
          relationships: c.relationships || "",
          appearance: c.appearance || "",
          outfitHomewear: c.outfitHomewear || "",
          outfitWorkwear: c.outfitWorkwear || "",
          outfitSleepwear: c.outfitSleepwear || "",
          outfitTops: c.outfitTops || "",
          outfitBottoms: c.outfitBottoms || "",
          accessories: c.accessories || "",
          favoriteFoods: c.favoriteFoods || "",
          dislikedFoods: c.dislikedFoods || "",
          voice: c.voice || "",
          voiceInstruct: c.voiceInstruct || "",
          color: c.color || "",
        },
      },
    },
  };
}

export function cardToCharacter(card, ns) {
  const d = card && card.data ? card.data : card || {};
  const ext = (d.extensions && d.extensions.rpchat) || {};
  return {
    id: uid(),
    ns,
    name: String(d.name || "Imported").slice(0, 80),
    description: String(d.description || "").slice(0, 20000),
    personality: String(d.personality || "").slice(0, 10000),
    innerPersonality: String(ext.innerPersonality || "").slice(0, 10000),
    personaBreakthrough: !!ext.personaBreakthrough,
    backstory: String(ext.backstory || "").slice(0, 10000),
    speechStyle: String(ext.speechStyle || "").slice(0, 10000),
    relationships: String(ext.relationships || "").slice(0, 10000),
    appearance: String(ext.appearance || "").slice(0, 10000),
    outfitHomewear: String(ext.outfitHomewear || "").slice(0, 10000),
    outfitWorkwear: String(ext.outfitWorkwear || "").slice(0, 10000),
    outfitSleepwear: String(ext.outfitSleepwear || "").slice(0, 10000),
    outfitTops: String(ext.outfitTops || "").slice(0, 10000),
    outfitBottoms: String(ext.outfitBottoms || "").slice(0, 10000),
    accessories: String(ext.accessories || "").slice(0, 10000),
    favoriteFoods: String(ext.favoriteFoods || "").slice(0, 10000),
    dislikedFoods: String(ext.dislikedFoods || "").slice(0, 10000),
    scenario: String(d.scenario || "").slice(0, 10000),
    firstMessage: String(d.first_mes || "").slice(0, 20000),
    exampleDialogue: String(d.mes_example || "").slice(0, 20000),
    voice: ext.voice || "",
    voiceInstruct: String(ext.voiceInstruct || "").slice(0, 1000),
    color: ext.color || "",
    tags: Array.isArray(d.tags) ? d.tags.slice(0, 20).map(String) : [],
    avatar: null,
    lorebookId: null,
    createdAt: Date.now(),
  };
}

export async function exportCardPng(c, avatarDataUrl) {
  const json = JSON.stringify(characterToCardV2(c));
  let pngBytes;
  if (avatarDataUrl && avatarDataUrl.startsWith("data:image/png")) {
    pngBytes = new Uint8Array(await (await fetch(avatarDataUrl)).arrayBuffer());
  } else {
    const canvas = document.createElement("canvas");
    canvas.width = 400;
    canvas.height = 600;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = c.color || "#1e2330";
    ctx.fillRect(0, 0, 400, 600);
    ctx.fillStyle = "#e6e9f0";
    ctx.font = "bold 160px system-ui";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText((c.name || "?").charAt(0).toUpperCase(), 200, 280);
    ctx.font = "24px system-ui";
    ctx.fillText((c.name || "").slice(0, 24), 200, 480);
    const blob = await new Promise((r) => canvas.toBlob(r, "image/png"));
    pngBytes = new Uint8Array(await blob.arrayBuffer());
  }
  const withText = pngInsertText(pngBytes, "chara", utf8ToB64(json));
  return new Blob([withText], { type: "image/png" });
}

// ---------------------------------------------------------------- lorebook formats
// SillyTavern world-info <-> rpchat book conversion + multi-format import
// detection. ST-only fields (position/depth, recursion flags, groups,
// sticky/cooldown/delay, triggers, characterFilter, ...) have no /chat
// equivalent: dropped on import, defaulted on export.

function stEntryToRpchat(e, i) {
  const prob = typeof e.probability === "number" ? e.probability : 100;
  return {
    id: "e" + (e.uid ?? i),
    keys: (e.key || []).map((k) => String(k).trim()).filter(Boolean),
    secondaryKeys: (e.keysecondary || []).map((k) => String(k).trim()).filter(Boolean),
    content: String(e.content || ""),
    comment: String(e.comment || ""),
    constant: !!e.constant,
    selective: !!e.selective,
    probability: e.useProbability === false ? 1 : Math.min(1, Math.max(0, prob / 100)),
    order: typeof e.order === "number" ? e.order : 100,
    enabled: !e.disable,
    // ST unset = substring matching (its global default is off); /chat's own
    // default is whole-word, so pin the ST behavior explicitly.
    wholeWords: e.matchWholeWords == null ? false : !!e.matchWholeWords,
  };
}

export function bookToStWorldInfo(b) {
  const entries = {};
  (b.entries || []).forEach((e, i) => {
    entries[String(i)] = {
      uid: i,
      key: e.keys || [],
      keysecondary: e.secondaryKeys || [],
      comment: e.comment || "",
      content: e.content || "",
      constant: !!e.constant,
      vectorized: false,
      selective: !!e.selective,
      selectiveLogic: 0,
      addMemo: true,
      order: e.order ?? 100,
      position: 0,
      disable: e.enabled === false,
      ignoreBudget: false,
      excludeRecursion: false,
      preventRecursion: false,
      matchPersonaDescription: false,
      matchCharacterDescription: false,
      matchCharacterPersonality: false,
      matchCharacterDepthPrompt: false,
      matchScenario: false,
      matchCreatorNotes: false,
      delayUntilRecursion: false,
      probability: Math.round((e.probability ?? 1) * 100),
      useProbability: true,
      depth: 4,
      outletName: "",
      group: "",
      groupOverride: false,
      groupWeight: 100,
      scanDepth: null,
      caseSensitive: null,
      matchWholeWords: e.wholeWords !== false,
      useGroupScoring: null,
      automationId: "",
      role: null,
      sticky: 0,
      cooldown: 0,
      delay: 0,
      triggers: [],
      displayIndex: i,
      characterFilter: { isExclude: false, names: [], tags: [] },
    };
  });
  return { entries };
}

// Detect + convert a lorebook JSON file into rpchat book records. Accepts:
// rpchat bundle (books only), a single rpchat book, ST world-info
// ({entries:{...}} or an entry array), or an ST card with character_book.
// Character-bound books become world books: their character isn't imported.
export function lorebooksFromJson(raw, ns) {
  if (!raw || typeof raw !== "object") throw new Error("Not a lorebook JSON file.");
  const mkBook = (name, entries) => ({
    id: uid(), ns, name: String(name || "Imported lorebook").slice(0, 80),
    scope: "world", characterId: null, entries, createdAt: Date.now(),
  });
  const normEntry = (e, i) => {
    const out = {
      id: String(e.id ?? "e" + i),
      keys: Array.isArray(e.keys) ? e.keys.map(String) : [],
      secondaryKeys: Array.isArray(e.secondaryKeys) ? e.secondaryKeys.map(String) : [],
      content: String(e.content || ""),
      comment: String(e.comment || ""),
      constant: !!e.constant,
      selective: !!e.selective,
      probability: typeof e.probability === "number" ? Math.min(1, Math.max(0, e.probability)) : 1,
      order: typeof e.order === "number" ? e.order : 100,
      enabled: e.enabled !== false,
    };
    if (typeof e.wholeWords === "boolean") out.wholeWords = e.wholeWords;
    if (Array.isArray(e.vector)) out.vector = e.vector;
    return out;
  };
  const stEntries = (entries) => {
    const list = Array.isArray(entries) ? entries : Object.values(entries || {});
    return list.map((e, i) => stEntryToRpchat(e, i));
  };
  if (raw.rpchat != null) {
    if (raw.rpchat !== 1) throw new Error("Unsupported bundle version.");
    const books = (raw.books || []).filter((b) => b && Array.isArray(b.entries));
    if (!books.length) throw new Error("Bundle contains no lorebooks.");
    return books.map((b) => mkBook(b.name, b.entries.map(normEntry)));
  }
  if (raw.entries && typeof raw.entries === "object") {
    const list = Array.isArray(raw.entries) ? raw.entries : Object.values(raw.entries);
    const stLike = !Array.isArray(raw.entries) ||
      list.some((e) => e && typeof e === "object" && ("key" in e || "uid" in e));
    return [mkBook(raw.name, stLike ? stEntries(raw.entries) : list.map(normEntry))];
  }
  const d = raw.data && typeof raw.data === "object" ? raw.data : raw;
  if (d.character_book && d.character_book.entries) {
    return [mkBook(d.character_book.name || d.name, stEntries(d.character_book.entries))];
  }
  throw new Error("Unrecognized lorebook format (rpchat bundle/book, SillyTavern world-info, or a card with character_book).");
}
