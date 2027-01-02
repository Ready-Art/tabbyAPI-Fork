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

import { cosine, chunkText } from "./prompt.js?v=20270102b";
import * as api from "./api.js?v=20270102b";
import { put } from "./store.js?v=20270102b";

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

// Eagerly embed a whole document at upload/save time so its vectors are ready
// before any chat (the default for semantic docs). Full-context ("persistent")
// documents are injected whole into the prompt and need no embedding — skipped.
// Chunks + vectors + embedModel are cached on the record. Throws on API failure
// so the caller can fall back to lazy embedding at first retrieval.
export async function embedDoc(doc, embedModel = "", deps = null) {
  if (!doc || doc.fullContext) return doc;
  const embed = (deps && deps.embeddings) || api.embeddings;
  const chunks = chunkDoc(doc);
  if (!chunks.length) { doc.chunks = []; doc.embedModel = embedModel; return doc; }
  const vecs = await embed(chunks.map((c) => c.text.slice(0, 4000)));
  doc.chunks = chunks.map((c, i) => ({ ...c, vector: vecs[i] }));
  doc.embedModel = embedModel;
  return doc;
}

// Semantic retrieval over the attached, non-fullContext documents. Embeds any
// chunks lacking a vector (cached on the record; re-embedded when the embedding
// model changes), scores the query against them, optionally reranks, and caps
// the result to the token budget. Degrades to [] when embeddings are unavailable
// or the key lacks permission — full-context docs still work regardless.
export async function retrieveKB(chat, docs, queryText, embedModel = "", deps = null, scope = null) {
  const s = kbSettings(chat);
  if (!s.kbSemantic) return [];
  let sem = (docs || []).filter((d) => d && !d.fullContext && docText(d).trim());
  // Active-directory scoping: only the browsed document, only chunks under the
  // browsed folder (prefix is an original full path; "" = the whole document).
  if (scope && scope.docId) {
    sem = sem.filter((d) => d.id === scope.docId);
  }
  if (!sem.length || !queryText || !queryText.trim()) return [];
  const inScope = (p) => !scope || !scope.docId || !scope.prefix || p === scope.prefix || p.startsWith(scope.prefix + "/");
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
        if (Array.isArray(c.vector) && inScope(c.path)) cands.push({ doc: d, c, score: cosine(qv, c.vector) });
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

// ---------------------------------------------------------------- filesystem tree

// Build a folder/file tree from a directory document's files[{path,text}].
// A shared top-level folder (the directory's own name, as webkitRelativePath
// produces) is stripped so the tree shows the folder's CONTENTS under the doc
// node. Each node keeps its ORIGINAL full path (file) / prefix (dir) so rename
// and delete operate on the real paths. Dirs sort before files, then by name.
export function buildFileTree(files) {
  const list = (files || []).filter((f) => f && typeof f.path === "string" && f.path);
  if (!list.length) return [];
  const segs = list.map((f) => f.path.split("/"));
  const first = segs[0][0];
  const strip = segs.every((s) => s.length > 1 && s[0] === first) ? first : null;
  const root = { children: {} };
  for (const f of list) {
    const parts = f.path.split("/");
    const rel = strip ? parts.slice(1) : parts;
    let node = root;
    const acc = strip ? [strip] : [];   // original full path
    const racc = [];                     // path relative to the doc root
    for (let i = 0; i < rel.length; i++) {
      const name = rel[i];
      acc.push(name); racc.push(name);
      const isFile = i === rel.length - 1;
      if (!node.children[name]) node.children[name] = { name, type: isFile ? "file" : "dir", children: {}, path: acc.join("/"), rel: racc.join("/") };
      node = node.children[name];
      if (isFile) { node.type = "file"; node.file = f; }
    }
  }
  const toArray = (n) => Object.values(n.children)
    .map((c) => ({ name: c.name, type: c.type, path: c.path, rel: c.rel, file: c.file || null, children: c.type === "dir" ? toArray(c) : [] }))
    .sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === "dir" ? -1 : 1));
  return toArray(root);
}

// Children of a folder (relative path; "" = the document root) for the browser.
export function treeChildren(files, relDir) {
  let nodes = buildFileTree(files);
  if (!relDir) return nodes;
  for (const seg of relDir.split("/")) {
    const next = nodes.find((n) => n.type === "dir" && n.name === seg);
    if (!next) return [];
    nodes = next.children;
  }
  return nodes;
}

// The folder node at a relative path (null at root / when missing). Its .path
// is the ORIGINAL full prefix used to scope retrieval and rename/delete.
export function treeNode(files, relDir) {
  if (!relDir) return null;
  let nodes = buildFileTree(files);
  let node = null;
  for (const seg of relDir.split("/")) {
    node = nodes.find((n) => n.type === "dir" && n.name === seg);
    if (!node) return null;
    nodes = node.children;
  }
  return node;
}

// Rename a file (exact path) or a folder (path prefix) within a directory's
// files. Returns a new files array; unrelated files pass through untouched.
export function renamePath(files, oldPath, newPath) {
  if (!oldPath || !newPath || oldPath === newPath) return files || [];
  return (files || []).map((f) => {
    if (f.path === oldPath) return { ...f, path: newPath };
    if (f.path.startsWith(oldPath + "/")) return { ...f, path: newPath + f.path.slice(oldPath.length) };
    return f;
  });
}

// Remove a file (exact path) or a whole folder (path prefix) from a directory.
export function removePath(files, prefix) {
  return (files || []).filter((f) => f.path !== prefix && !f.path.startsWith(prefix + "/"));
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