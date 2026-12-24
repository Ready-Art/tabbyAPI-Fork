// Roleplay Chat — prompt construction (cache-optimal), lorebook engine,
// emotion parsing, macros, and the safe markdown renderer.
//
// Cache contract: the fork's prompt cache reuses K/V only on strict prefix
// extension. buildMessages() therefore emits a stable system block followed
// by an append-only history. Lore activations are permanent inline messages
// (never moved/removed), so every normal turn only appends.

import { get, put } from "./store.js";
import * as api from "./api.js";
import { breakthroughActive } from "./persona.js";

export const DEFAULT_NARRATION = `<entry title="constraints">
- **Role:** Narrator and NPC Controller.
- **Primary Goal:** Narrate the scene and the universe as {{user}} adventures through it.
- **Strict Prohibition:** NEVER write dialogue, internal monologue, or actions for {{user}}. This is a hard constraint.
- **Interaction Format:** Use **Character Name**: "{Dialogue}" for all NPCs. The character name should be bolded.
- **Naming Convention:** Every single character must be given a unique name.
- **NPC Behavior:** Characters will lie or hide information based on personality, stakes, and sensitivity.
- **Formatting:** Do not use em dashes (—).
- **Response Termination:** Stop writing immediately when {{user}} is expected to act or speak.
</entry>`;

export const EMOTIONS = [
  "neutral", "happy", "amused", "sad", "angry", "annoyed", "surprised",
  "fearful", "disgusted", "thinking", "confused", "embarrassed", "smug",
  "affectionate", "determined", "hopeful", "bored", "mischievous",
];

export const EMOTION_ICON = {
  neutral: "😐", happy: "😊", amused: "😄", sad: "😢", angry: "😠",
  annoyed: "😒", surprised: "😲", fearful: "😨", disgusted: "🤢",
  thinking: "🤔", confused: "😕", embarrassed: "😳", smug: "😏",
  affectionate: "🥰", determined: "😤", hopeful: "🌟", bored: "🥱",
  mischievous: "😈",
};

export function macros(text, { persona, characters }) {
  if (!text) return "";
  const userName = persona ? persona.name : "User";
  const charName = characters && characters.length ? characters[0].name : "Character";
  return String(text)
    .replaceAll("{{user}}", userName)
    .replaceAll("{{User}}", userName)
    .replaceAll("{{char}}", charName)
    .replaceAll("{{Char}}", charName)
    .replaceAll("{{persona}}", persona ? persona.description || "" : "");
}

function characterBlock(c, persona, chars) {
  const m = (t) => macros(t, { persona, characters: chars });
  const parts = [`### ${c.name}`];
  if (c.description) parts.push(m(c.description));
  if (c.backstory) parts.push(`Backstory: ${m(c.backstory)}`);
  // Persona breakthrough: the inner persona is WITHHELD from the static profile
  // and re-injected at depth0 from the breakthrough turn (persona.js). The
  // outward personality stays, labelled so the model keeps the mask on early
  // turns. Without breakthrough the inner persona stays in the profile as before.
  const bt = breakthroughActive(c);
  if (c.personality) parts.push(`${bt ? "Personality (outward behavior)" : "Personality"}: ${m(c.personality)}`);
  if (c.speechStyle) parts.push(`Speech style: ${m(c.speechStyle)}`);
  if (c.innerPersonality && !bt)
    parts.push(`Inner personality (hidden motives, may contradict outward behavior): ${m(c.innerPersonality)}`);
  if (c.relationships) parts.push(`Relationships: ${m(c.relationships)}`);
  if (c.appearance) parts.push(`Appearance: ${m(c.appearance)}`);
  if (c.outfitHomewear) parts.push(`Homewear: ${m(c.outfitHomewear)}`);
  if (c.outfitWorkwear) parts.push(`Workwear: ${m(c.outfitWorkwear)}`);
  if (c.outfitSleepwear) parts.push(`Sleepwear: ${m(c.outfitSleepwear)}`);
  if (c.outfitTops) parts.push(`Tops: ${m(c.outfitTops)}`);
  if (c.outfitBottoms) parts.push(`Bottoms: ${m(c.outfitBottoms)}`);
  if (c.accessories) parts.push(`Accessories: ${m(c.accessories)}`);
  if (c.favoriteFoods) parts.push(`Favorite food & drinks: ${m(c.favoriteFoods)}`);
  if (c.dislikedFoods) parts.push(`Disliked food & drinks: ${m(c.dislikedFoods)}`);
  if (c.scenario) parts.push(`Scenario: ${m(c.scenario)}`);
  if (c.exampleDialogue) parts.push(`Example dialogue:\n${m(c.exampleDialogue)}`);
  return parts.join("\n");
}

// The user's top-level system prompt: a per-chat override replaces the global
// default; empty fields fall through. Returned trimmed ("" = none).
export function effectiveTopSystem(chat, globalTop) {
  const own = ((chat && chat.topSystem) || "").trim();
  return own || (globalTop || "").trim();
}

// Ephemeral RPG state note — ALWAYS depth0 (appended to the final user message
// by buildRequest), never in the stable system prefix: the sheet changes every
// turn, and putting it in buildSystem would re-prefill the whole chat. Compact
// current state so the narrator stays consistent with the engine's numbers.
export function rpgStateNote(chat) {
  const r = chat && chat.rpg;
  if (!r || !r.enabled) return "";
  const lines = ["[RPG state — tracked by the game engine. Narrate consistently with it; never print it as a meta menu unless the player asks for their sheet.]"];
  if (r.stats && r.stats.length) {
    lines.push(r.stats.map((s) => `${s.name} ${s.cur}${s.kind === "pool" ? "/" + s.max : ""}`).join(" · "));
  }
  const active = (r.quests || []).filter((q) => q.status === "active");
  if (active.length) lines.push("Active quests: " + active.map((q) => q.title).join("; "));
  if (r.inventory && r.inventory.length) lines.push("Inventory: " + r.inventory.map((it) => `${it.name} ×${it.qty}`).join(", "));
  if (r.npcs && r.npcs.length) lines.push("NPCs met: " + r.npcs.map((n) => `${n.name} (${n.disposition || "neutral"})`).join(", "));
  return lines.join("\n");
}

export function buildSystem(chat, characters, persona, books, kbSystem = "", topSystem = "") {
  // The top prompt sits ABOVE everything — including a full systemOverride.
  const top = topSystem && topSystem.trim()
    ? macros(topSystem, { persona, characters }) + "\n\n"
    : "";
  if (chat.systemOverride && chat.systemOverride.trim()) {
    return top + macros(chat.systemOverride, { persona, characters });
  }
  const m = (t) => macros(t, { persona, characters });
  const blocks = [];
  blocks.push(
    "You are the roleplay engine for an interactive story. Stay in character at all times; never break the fourth wall, never mention being an AI."
  );
  if (chat.universe && chat.universe.trim()) {
    const w = chat.world || {};
    const meta = [w.genre && `Genre: ${w.genre}`, w.tone && `Tone: ${w.tone}`].filter(Boolean).join(". ");
    blocks.push(`## Universe\n${meta ? meta + "\n" : ""}${m(chat.universe)}`);
  }
  // Scenario-builder world details: history that shaped the present, and the
  // powers competing inside it. Stable-prefix content like the universe.
  const world = chat.world;
  if (world && world.timeline && world.timeline.length) {
    blocks.push(`## World timeline (history that shaped the present)\n` + world.timeline.map((t) =>
      m(`- ${t.when}: ${t.event}${t.impact ? " Now: " + t.impact : ""}`)).join("\n"));
  }
  if (world && world.factions && world.factions.length) {
    blocks.push(`## Factions\n` + world.factions.map((f) =>
      m(`- ${f.name}${f.kind ? ` (${f.kind})` : ""}: ${f.goal}` +
        (f.methods ? ` Methods: ${f.methods}` : "") +
        (f.leader ? ` Leader: ${f.leader}.` : "") +
        (f.relations ? ` Relations: ${f.relations}` : "") +
        (f.secret ? ` Secret (hidden — let it surface only through play): ${f.secret}` : ""))).join("\n"));
  }
  // Optional CYOA skeleton: the narrator steers the story through these
  // decision points live (progress is tracked from the history, not a counter).
  const cyoa = chat.cyoa;
  if (cyoa && cyoa.acts && cyoa.acts.length) {
    const lines = [];
    if (cyoa.premise) lines.push(`Premise: ${m(cyoa.premise)}`);
    cyoa.acts.forEach((a, i) => {
      lines.push(`${i + 1}. ${a.title || "Decision point"} — ${m(a.situation)}`);
      for (const c of a.choices || []) lines.push(`   - ${m(c.label)} → ${m(c.outcome)}`);
    });
    if (cyoa.endings && cyoa.endings.length) {
      lines.push(`Endings:`);
      for (const e of cyoa.endings) lines.push(`- ${e.name || "Ending"} (${m(e.condition)}): ${m(e.description)}`);
    }
    lines.push(
      `Run this as a choose-your-own adventure: steer the story toward the next decision point it has not reached yet ` +
      `(track progress from the history). Present its choices naturally through the scene and NPCs — never as a numbered meta menu. ` +
      `When the user takes a path (or improvises), honor the matching consequence — map improvised actions to the closest branch — ` +
      `and move the story on to the next decision point. Never choose for the user. After the final decision point, resolve into ` +
      `the ending that best fits the choices made.`
    );
    blocks.push(`## Adventure structure (choose your own adventure)\n` + lines.join("\n"));
  }
  if (chat.narrationMode) {
    blocks.push(`## Narration\n${m(chat.narrationPrompt || DEFAULT_NARRATION)}`);
  }
  if (persona) {
    blocks.push(
      `## The user's persona\nThe user plays ${persona.name}.${persona.description ? " " + m(persona.description) : ""}\nNever write dialogue, thoughts or actions for ${persona.name}.`
    );
  }
  if (characters.length) {
    blocks.push(`## Characters\n${characters.map((c) => characterBlock(c, persona, characters)).join("\n\n")}`);
  }
  // Constant lorebook entries live in the stable block (they never change
  // mid-chat without an explicit edit, which is warned as a re-prefill).
  const constant = [];
  for (const b of books) {
    for (const e of b.entries || []) {
      if (e.enabled !== false && e.constant && e.content) {
        constant.push(`[${b.name}: ${e.comment || "entry"}]\n${m(e.content)}`);
      }
    }
  }
  if (constant.length) blocks.push(`## World facts\n${constant.join("\n\n")}`);
  // Full-context knowledge-base documents live in the stable block (like
  // constant lore). Semantic KB excerpts are ephemeral depth-0, not here.
  if (kbSystem) blocks.push(kbSystem);
  if (chat.settings.emotions) {
    blocks.push(
      `## Expression format\nWhen a character speaks, write exactly: **Name** [emotion]: "dialogue"\n` +
      `Valid emotions: ${EMOTIONS.join(", ")}.\n` +
      `Pick the emotion from the character's personality, inner motives and the scene. Characters may mask what they truly feel; ` +
      `let emotions shift naturally with events, never stay flat or predictable. Actions and narration are plain prose without tags. ` +
      `Only tag named characters, never the narrator.`
    );
  } else {
    blocks.push(`When a character speaks, write **Name**: "dialogue" with the name bolded.`);
  }
  blocks.push(
    `Write in third person past or present tense consistently with the story. Never speak, act or decide for the user's persona. ` +
    `End the reply when the user is expected to act or speak.`
  );
  return top + blocks.join("\n\n");
}

// Append-only history → OAI messages. Lore/summary messages are ordinary
// history items; nothing is ever reordered or removed here.
export function buildMessages(chat, characters, persona, books, kbSystem = "", topSystem = "") {
  const msgs = [{ role: "system", content: buildSystem(chat, characters, persona, books, kbSystem, topSystem) }];
  for (const msg of chat.messages) {
    if (msg.role === "assistant") {
      const out = { role: "assistant", content: msg.content || "" };
      msgs.push(out);
    } else if (msg.images && msg.images.length) {
      const parts = [];
      if (msg.content) parts.push({ type: "text", text: msg.content });
      for (const url of msg.images) parts.push({ type: "image_url", image_url: { url } });
      msgs.push({ role: "user", content: parts });
    } else {
      msgs.push({ role: "user", content: msg.content || "" });
    }
  }
  return msgs;
}

// ---------------------------------------------------------------- token estimate

export function estimateTokens(text, calib) {
  const chars = (text || "").length;
  return Math.ceil(chars * (calib > 0 ? calib : 1 / 3.8));
}

export function chatTokenEstimate(chat, characters, persona, books, kbSystem = "", topSystem = "") {
  const sys = buildSystem(chat, characters, persona, books, kbSystem, topSystem);
  let chars = sys.length;
  for (const m of chat.messages) chars += (m.content || "").length + 24; // role/template overhead
  const tokens = Math.ceil(chars * (chat.calib > 0 ? chat.calib : 1 / 3.8));
  return tokens;
}

export function contextBudget(info, chat, maxSeqOverride) {
  const maxSeq = maxSeqOverride || (info && info.model && info.model.max_seq_len) || 32768;
  const reserve = (chat.settings.maxTokens || 4096) + 256;
  return Math.max(1024, maxSeq - reserve);
}

// ---------------------------------------------------------------- lorebook engine

function entryUid(bookId, entry) {
  return bookId + ":" + entry.id;
}

function keyMatches(key, text, wholeWords) {
  if (!key) return false;
  const k = key.trim();
  if (!k) return false;
  if (!wholeWords) return text.includes(k.toLowerCase());
  const esc = k.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  try {
    return new RegExp("(^|[^\\p{L}\\p{N}])" + esc + "($|[^\\p{L}\\p{N}])", "u").test(text);
  } catch {
    return text.includes(k.toLowerCase());
  }
}

export function collectBooks(chat, allBooks, characters) {
  const ids = new Set(chat.bookIds || []);
  for (const c of characters) {
    if (c.lorebookId) ids.add(c.lorebookId);
  }
  return allBooks.filter((b) => ids.has(b.id));
}

function scanText(chat, depth, extra = "") {
  const recent = chat.messages
    .filter((m) => m.kind !== "lore" && m.kind !== "summary" && m.kind !== "dice")
    .slice(-depth)
    .map((m) => m.content || "")
    .join("\n");
  return (recent + "\n" + extra).toLowerCase();
}

// Keyword activation (synchronous). Returns entries to append, in order.
export function keywordActivations(chat, books, persona, characters, pendingText = "") {
  const text = scanText(chat, chat.settings.loreScanDepth || 4, pendingText);
  const out = [];
  const sorted = [];
  for (const b of books) for (const e of b.entries || []) sorted.push({ b, e });
  sorted.sort((a, z) => (a.e.order || 100) - (z.e.order || 100));
  for (const { b, e } of sorted) {
    if (e.enabled === false || !e.content) continue;
    if (e.constant) continue; // lives in the system block
    const uid = entryUid(b.id, e);
    if (chat.activated.includes(uid)) continue;
    const keys = (e.keys || []).map((k) => String(k));
    const primary = keys.some((k) => keyMatches(k, text, e.wholeWords !== false));
    if (!primary) continue;
    if (e.selective && (e.secondaryKeys || []).length) {
      const secondary = e.secondaryKeys.some((k) => keyMatches(String(k), text, e.wholeWords !== false));
      if (!secondary) continue;
    }
    if (typeof e.probability === "number" && e.probability < 1 && Math.random() > e.probability) continue;
    out.push({ uid, book: b, entry: e });
  }
  return out;
}

// Semantic activation via embeddings (+ optional rerank). Vectors cached on
// the entry record. Returns entries to append. Degrades silently on 403.
export async function semanticActivations(chat, books, persona, characters, pendingText = "") {
  if (!chat.settings.loreSemantic) return [];
  const text = scanText(chat, chat.settings.loreScanDepth || 4, pendingText);
  if (!text.trim()) return [];
  const candidates = [];
  for (const b of books) {
    for (const e of b.entries || []) {
      if (e.enabled === false || e.constant || !e.content) continue;
      if (chat.activated.includes(entryUid(b.id, e))) continue;
      candidates.push({ b, e });
    }
  }
  if (!candidates.length) return [];
  try {
    // Embed entries lacking a vector (batched, cached on the book record).
    const need = candidates.filter((c) => !Array.isArray(c.e.vector));
    if (need.length) {
      const vecs = await api.embeddings(need.map((c) => c.e.content.slice(0, 4000)));
      need.forEach((c, i) => {
        c.e.vector = vecs[i];
      });
      for (const b of books) await put("books", b);
    }
    const [qv] = await api.embeddings([text.slice(0, 4000)]);
    const scored = candidates.map((c) => ({ ...c, score: cosine(qv, c.e.vector) }));
    scored.sort((a, z) => z.score - a.score);
    let top = scored.filter((s) => s.score >= (chat.settings.loreThreshold || 0.6)).slice(0, 3);
    if (chat.settings.loreRerank && top.length > 1) {
      try {
        const rr = await api.rerank(text.slice(0, 4000), top.map((t) => t.e.content.slice(0, 4000)), top.length);
        top = rr.map((r) => top[r.index]).filter(Boolean);
      } catch { /* rerank optional */ }
    }
    return top.map((t) => ({ uid: entryUid(t.b.id, t.e), book: t.b, entry: t.e }));
  } catch {
    return []; // permission/model unavailable → keyword-only
  }
}

export function cosine(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

export function loreMessage(act, persona, characters) {
  const content = macros(act.entry.content, { persona, characters });
  return {
    id: "lore-" + act.uid + "-" + Date.now(),
    role: "user",
    kind: "lore",
    name: act.book.name,
    title: act.entry.comment || act.entry.keys?.[0] || "entry",
    content: `[Lore: ${act.entry.comment || act.book.name}]\n${content}`,
    ts: Date.now(),
  };
}

// ---------------------------------------------------------------- emotions / speakers

const SPEAKER_RE = /\*\*([^*\n]{1,40})\*\*\s*(?:\[([a-zA-Z ]{1,24})\])?\s*:?/g;

// Split assistant text into speaker-attributed segments for rendering/TTS.
export function parseSegments(text, castNames) {
  const segments = [];
  let last = 0;
  let current = null;
  const names = new Set((castNames || []).map((n) => n.toLowerCase()));
  for (const match of text.matchAll(SPEAKER_RE)) {
    const name = match[1].trim();
    const isCast = names.size === 0 || names.has(name.toLowerCase());
    if (!isCast) continue;
    if (match.index > last) {
      const narration = text.slice(last, match.index).trim();
      if (narration) segments.push({ name: null, emotion: null, text: narration });
    }
    current = { name, emotion: (match[2] || "").trim().toLowerCase() || null, text: "" };
    segments.push(current);
    last = match.index + match[0].length;
  }
  const tail = text.slice(last).trim();
  if (tail) {
    if (current) current.text = tail;
    else segments.push({ name: null, emotion: null, text: tail });
  }
  return segments;
}

export function extractEmotions(text, chat, castNames) {
  const names = new Set((castNames || []).map((n) => n.toLowerCase()));
  let changed = false;
  for (const match of text.matchAll(SPEAKER_RE)) {
    const name = match[1].trim();
    if (names.size && !names.has(name.toLowerCase())) continue;
    const emotion = (match[2] || "").trim().toLowerCase();
    if (emotion && EMOTIONS.includes(emotion)) {
      const prev = chat.emotions[name];
      if (!prev || prev.emotion !== emotion) {
        chat.emotions[name] = { emotion, ts: Date.now() };
        changed = true;
      }
    }
  }
  return changed;
}

// ---------------------------------------------------------------- safe rendering

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// Escape-first restricted markdown. No raw HTML path exists.
export function md(text) {
  let h = esc(text || "");
  h = h.replace(/```([\s\S]*?)```/g, (_, code) => "<pre>" + code.replace(/^\n/, "") + "</pre>");
  h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>");
  h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  h = h.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
  h = h.replace(/^&gt; ?(.*)$/gm, "<blockquote>$1</blockquote>");
  h = h.replace(/\n/g, "<br>");
  return h;
}

// Apply client display rules (find/replace regex) to raw text BEFORE render.
export function applyDisplayRules(text, rules) {
  let out = text || "";
  for (const r of rules || []) {
    if (!r || !r.find || r.enabled === false) continue;
    if (r.find.length > 500 || out.length > 200000) continue;
    try {
      const re = new RegExp(r.find, r.flags || "g");
      out = out.replace(re, (r.replace || "").slice(0, 2000));
    } catch { /* invalid pattern — skip */ }
  }
  return out;
}

export function stripForSpeech(text) {
  return (text || "")
    .replace(/\*\*([^*\n]+)\*\*\s*(?:\[[a-zA-Z ]{1,24}\])?\s*:?/g, "$1: ")
    .replace(/[*_`#>]/g, "")
    .replace(/\[Lore:[^\]]*\]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function chunkText(text, size = 500) {
  const chunks = [];
  let rest = text;
  while (rest.length > size) {
    let cut = rest.lastIndexOf(". ", size);
    if (cut < size * 0.4) cut = rest.lastIndexOf(" ", size);
    if (cut < size * 0.4) cut = size;
    chunks.push(rest.slice(0, cut + 1).trim());
    rest = rest.slice(cut + 1).trim();
  }
  if (rest) chunks.push(rest);
  return chunks;
}
