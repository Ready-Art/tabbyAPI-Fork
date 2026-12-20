// Roleplay Chat — knowledge base (both modes, separate libraries).
// Pure logic: document text, chunking, semantic retrieval (embeddings +
// optional rerank) and the two prompt blocks. app.js owns storage/UI/wiring.
//
// Two injection paths per attached document:
//   * fullContext=true  → the WHOLE doc lives in the stable system block
//     (buildKBSystemBlock). Editing it re-prefills once (user opted in).
//   * fullContext=false → semantic RAG: chunks are embedded once (vectors
//     cached on the record), the user's message retrieves the top-k relevant
//     chunks, injected as EPHEMERAL depth-0 context (buildKBContextBlock) —
//     never persisted, so the append-only prompt cache stays intact.
//
// Roleplay and coding/assistant libraries are separated by record.mode; nothing
// crosses between modes. Documents come from local upload/paste only.

import { cosine, chunkText } from "./prompt.js";
import * as api from "./api.js";
import { put } from "./store.js";

export const KB_DEFAULTS = {
  kbSemantic: true,     // semantic retrieval for non-fullContext docs
  kbRerank: false,      // refine retrieved chunks with the reranker
  kbThreshold: 0.5,     // cosine floor for a chunk to qualify
  kbTopK: 4,            // max chunks retrieved per turn
  kbBudget: 2000,       // token cap on the ephemeral knowledge block
};

export function kbSettings(chat) {
  return { ...KB_DEFAULTS, ...((chat && chat.settings) || {}) };
}

// Full text of a document. A directory concatenates its files under path
// headers so retrieved chunks and full-context injection both carry provenance.
export function docText(doc) {
  if (!doc) return "";
  if (doc.kind === "directory") {
    return (doc.files || []).map((f) => `### ${f.path}\n${f.text || ""}`).join("\n\n");
  }
  return doc.text || "";
}

export function docSize(doc) {
  return docText(doc).length;
}

// Stable system block for full-context documents (empty when none).
export function buildKBSystemBlock(docs) {
  const full = (docs || []).filter((d) => d && d.fullContext && docText(d).trim());
  if (!full.length) return "";
  const parts = full.map((d) => `### ${d.name}${d.kind === "directory" ? " (directory)" : ""}\n${docText(d)}`);
  return "## Knowledge base\nReference material for this chat — treat it as ground truth when relevant.\n\n" +
    parts.join("\n\n");
}

// Chunk a document into {path, text} pieces for embedding. Sentence-aware
// chunking (prompt.js chunkText) keeps prose intact; code splits on whitespace.
export function chunkDoc(doc, size = 900) {
  const out = [];
  const pieces = doc.kind === "directory"
    ? (doc.files || []).map((f) => ({ path: f.path, text: f.text || "" }))
    : [{ path: doc.name, text: doc.text || "" }];
  for (const p of pieces) {
    for (const c of chunkText(p.text || "", size)) {
      if (c.trim()) out.push({ path: p.path, text: c });
    }
  }
  return out;
}

// Semantic retrieval over the attached, non-fullContext documents. Embeds any
// chunks lacking a vector (cached on the record; re-embedded when the embedding
// model changes), scores the query against them, optionally reranks, and caps
// the result to the token budget. Degrades to [] when embeddings are unavailable
// or the key lacks permission — full-context docs still work regardless.
export async function retrieveKB(chat, docs, queryText, embedModel = "", deps = null) {
  const s = kbSettings(chat);
  if (!s.kbSemantic) return [];
  const sem = (docs || []).filter((d) => d && !d.fullContext && docText(d).trim());
  if (!sem.length || !queryText || !queryText.trim()) return [];
  const embed = (deps && deps.embeddings) || api.embeddings;
  const rerank = (deps && deps.rerank) || api.rerank;
  const save = (deps && deps.put) || put;
  try {
    for (const d of sem) {
      if (!Array.isArray(d.chunks) || !d.chunks.length || d.embedModel !== embedModel) {
        d.chunks = chunkDoc(d).map((c) => ({ ...c, vector: null }));
        d.embedModel = embedModel;
      }
      const need = d.chunks.filter((c) => !Array.isArray(c.vector));
      if (need.length) {
        const vecs = await embed(need.map((c) => c.text.slice(0, 4000)));
        need.forEach((c, i) => { c.vector = vecs[i]; });
        await save("knowledge", d);
      }
    }
    const [qv] = await embed([queryText.slice(0, 4000)]);
    const cands = [];
    for (const d of sem) {
      for (const c of d.chunks || []) {
        if (Array.isArray(c.vector)) cands.push({ doc: d, c, score: cosine(qv, c.vector) });
      }
    }
    cands.sort((a, z) => z.score - a.score);
    let top = cands.filter((x) => x.score >= s.kbThreshold).slice(0, s.kbTopK);
    if (s.kbRerank && top.length > 1) {
      try {
        const rr = await rerank(queryText.slice(0, 4000), top.map((t) => t.c.text.slice(0, 4000)), top.length);
        top = rr.map((r) => top[r.index]).filter(Boolean);
      } catch { /* rerank optional */ }
    }
    const out = [];
    let used = 0;
    for (const t of top) {
      const cost = Math.ceil(t.c.text.length / 3.8);
      if (used + cost > s.kbBudget) break;
      used += cost;
      out.push({ name: t.doc.name, path: t.c.path, text: t.c.text, score: t.score });
    }
    return out;
  } catch {
    return []; // embeddings unavailable / permission denied → no semantic block
  }
}

// Ephemeral depth-0 block from retrieved chunks (empty when none).
export function buildKBContextBlock(hits) {
  if (!hits || !hits.length) return "";
  const parts = hits.map((x) => `[${x.name}${x.path && x.path !== x.name ? " · " + x.path : ""}]\n${x.text}`);
  return "[Knowledge base — relevant reference excerpts]\n" + parts.join("\n\n");
}

// The query for retrieval: the most recent real user message's text.
export function latestUserText(chat) {
  const msgs = (chat && chat.messages) || [];
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i];
    if (m.role !== "user" || m.kind === "summary" || m.kind === "lore" || m.kind === "dice") continue;
    if (typeof m.content === "string") return m.content;
    if (Array.isArray(m.content)) return m.content.filter((p) => p.type === "text").map((p) => p.text || "").join("\n");
  }
  return "";
}