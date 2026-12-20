// Knowledge base guards (Roleplay Chat /chat) — pure Node, no browser.
// Covers: separate roleplay/coding libraries (record.mode), per-chat attachment,
// full-context vs semantic injection, chunking/provenance, retrieval (threshold,
// top-k, budget, rerank, vector caching, model-change re-embed, degradation).
// Run: node tests/test_knowledge.mjs

import * as store from "../endpoints/web/static/chat/store.js";
import * as K from "../endpoints/web/static/chat/knowledge.js";

let pass = 0, fail = 0;
function ok(cond, label) { if (cond) pass++; else { fail++; console.error("FAIL:", label); } }

// ---------------------------------------------------------------- records & separation

{
  const f = store.newKnowledgeRecord("ns", { mode: "roleplay", name: "World bible", kind: "file", text: "lore" });
  ok(f.mode === "roleplay" && f.kind === "file" && f.text === "lore", "roleplay file record");
  ok(f.fullContext === false && Array.isArray(f.chunks) && f.chunks.length === 0, "defaults: semantic, empty chunks");
  ok(Array.isArray(f.files) && f.files.length === 0, "file record has no files array entries");
  const d = store.newKnowledgeRecord("ns", { mode: "assistant", name: "API", kind: "directory", files: [{ path: "a.py", text: "x" }, { path: "b.py", text: "y" }] });
  ok(d.mode === "assistant" && d.kind === "directory" && d.files.length === 2, "coding directory record");
  ok(d.text === "", "directory record carries files, not text");
  const bad = store.newKnowledgeRecord("ns", { mode: "weird", kind: "weird" });
  ok(bad.mode === "roleplay" && bad.kind === "file", "unknown mode/kind fall back to roleplay/file");
}

{
  const c = store.newChatRecord("ns", { title: "RP" });
  ok(Array.isArray(c.knowledgeIds) && c.knowledgeIds.length === 0, "roleplay chat starts with empty knowledgeIds");
  ok(c.settings.kbSemantic === true && c.settings.kbTopK === 4 && c.settings.kbBudget === 2000, "roleplay KB settings defaults");
  const a = store.newAssistantChatRecord("ns", { title: "Code" });
  ok(Array.isArray(a.knowledgeIds) && a.knowledgeIds.length === 0, "assistant chat starts with empty knowledgeIds");
  ok(a.settings.kbSemantic === true && a.settings.kbThreshold === 0.5, "assistant KB settings defaults");
  const c2 = store.newChatRecord("ns", { knowledgeIds: ["k1"] });
  ok(c2.knowledgeIds.length === 1 && c2.knowledgeIds[0] === "k1", "provided knowledgeIds survive creation");
}

// ---------------------------------------------------------------- doc text / size

{
  ok(K.docText({ kind: "file", text: "hello" }) === "hello", "file docText");
  const dir = { kind: "directory", files: [{ path: "a.py", text: "AAA" }, { path: "b.py", text: "BBB" }] };
  const t = K.docText(dir);
  ok(t.includes("### a.py") && t.includes("AAA") && t.includes("### b.py") && t.includes("BBB"), "directory docText carries path headers");
  ok(K.docSize(dir) === t.length, "docSize = docText length");
  ok(K.docText(null) === "" && K.docText({}) === "", "null/empty doc tolerated");
}

// ---------------------------------------------------------------- full-context system block

{
  const full = { name: "Bible", kind: "file", fullContext: true, text: "The world is round." };
  const sem = { name: "Notes", kind: "file", fullContext: false, text: "secret" };
  const block = K.buildKBSystemBlock([full, sem]);
  ok(block.includes("## Knowledge base") && block.includes("The world is round."), "full-context doc in system block");
  ok(!block.includes("secret"), "semantic doc NOT in system block");
  ok(K.buildKBSystemBlock([sem]) === "", "no full-context docs → empty block");
  ok(K.buildKBSystemBlock([]) === "" && K.buildKBSystemBlock(null) === "", "empty/null → empty block");
  const dirBlock = K.buildKBSystemBlock([{ name: "Src", kind: "directory", fullContext: true, files: [{ path: "m.py", text: "code" }] }]);
  ok(dirBlock.includes("(directory)") && dirBlock.includes("### m.py"), "directory full-context block");
}

// ---------------------------------------------------------------- chunking

{
  const long = "Sentence one. Sentence two. " .repeat(60);
  const chunks = K.chunkDoc({ kind: "file", name: "doc", text: long }, 200);
  ok(chunks.length > 1, "long file splits into multiple chunks");
  ok(chunks.every((c) => c.path === "doc"), "file chunks carry the doc name as path");
  ok(chunks.every((c) => c.text.length <= 220), "chunks respect the size target");
  const dirChunks = K.chunkDoc({ kind: "directory", files: [{ path: "a.py", text: "alpha" }, { path: "b.py", text: "beta" }] });
  ok(dirChunks.some((c) => c.path === "a.py") && dirChunks.some((c) => c.path === "b.py"), "directory chunks keep per-file provenance");
  ok(K.chunkDoc({ kind: "file", text: "   " }).length === 0, "blank text → no chunks");
}

// ---------------------------------------------------------------- context block + query

{
  ok(K.buildKBContextBlock([]) === "" && K.buildKBContextBlock(null) === "", "no hits → empty context block");
  const blk = K.buildKBContextBlock([{ name: "Doc", path: "Doc", text: "excerpt" }]);
  ok(blk.includes("[Knowledge base") && blk.includes("[Doc]") && blk.includes("excerpt"), "context block formats hits");
  const blk2 = K.buildKBContextBlock([{ name: "Src", path: "a.py", text: "code" }]);
  ok(blk2.includes("Src · a.py"), "directory hit shows file path");
}

{
  const chat = { messages: [
    { role: "user", kind: "normal", content: "first" },
    { role: "assistant", kind: "normal", content: "reply" },
    { role: "user", kind: "lore", content: "[Lore: x]" },
    { role: "user", kind: "summary", content: "summary" },
    { role: "user", kind: "normal", content: "latest question" },
  ] };
  ok(K.latestUserText(chat) === "latest question", "latest real user message is the query");
  ok(K.latestUserText({ messages: [{ role: "user", kind: "normal", content: [{ type: "text", text: "part" }, { type: "image_url" }] }] }) === "part", "array content → text parts");
  ok(K.latestUserText({ messages: [] }) === "" && K.latestUserText({}) === "", "no user message → empty query");
}

// ---------------------------------------------------------------- retrieval (fake embeddings)

// Fake embedder: presence vector over three keywords. cosine(query, chunk) is 1
// when they share a keyword, 0 otherwise — predictable scoring.
function makeEmbedder() {
  const calls = { texts: [] };
  const vec = (t) => {
    const s = String(t).toLowerCase();
    return [s.includes("alpha") ? 1 : 0, s.includes("beta") ? 1 : 0, s.includes("gamma") ? 1 : 0];
  };
  const embeddings = async (texts) => { calls.texts.push(...texts); return texts.map(vec); };
  return { embeddings, calls };
}
const noopPut = async () => {};
const semDoc = (name, text) => ({ id: name, name, kind: "file", fullContext: false, text, chunks: [], embedModel: "" });

{
  const { embeddings, calls } = makeEmbedder();
  const deps = { embeddings, put: noopPut };
  const chat = { settings: { ...store.defaultChatSettings() } };
  const docs = [semDoc("A", "alpha facts here"), semDoc("B", "beta facts here")];
  const hits = await K.retrieveKB(chat, docs, "tell me about alpha", "m1", deps);
  ok(hits.length === 1 && hits[0].name === "A", "retrieves the matching doc, not the other");
  ok(hits[0].text.includes("alpha"), "hit carries the chunk text");
  ok(docs[0].chunks.length >= 1 && Array.isArray(docs[0].chunks[0].vector), "vectors cached on the record");
  ok(docs[0].embedModel === "m1", "embed model recorded");
  const before = calls.texts.length;
  await K.retrieveKB(chat, docs, "alpha again", "m1", deps);
  ok(calls.texts.length === before + 1, "second call re-embeds only the query (chunks cached)");
  await K.retrieveKB(chat, docs, "alpha again", "m2", deps);
  ok(calls.texts.length > before + 1, "embedding-model change re-embeds chunks");
}

{
  const { embeddings } = makeEmbedder();
  const deps = { embeddings, put: noopPut };
  const chat = { settings: { ...store.defaultChatSettings(), kbSemantic: false } };
  ok((await K.retrieveKB(chat, [semDoc("A", "alpha")], "alpha", "m", deps)).length === 0, "kbSemantic off → no retrieval");
  const chat2 = { settings: { ...store.defaultChatSettings() } };
  ok((await K.retrieveKB(chat2, [{ ...semDoc("F", "alpha"), fullContext: true }], "alpha", "m", deps)).length === 0, "full-context docs excluded from semantic retrieval");
  ok((await K.retrieveKB(chat2, [semDoc("A", "alpha")], "  ", "m", deps)).length === 0, "blank query → no retrieval");
  ok((await K.retrieveKB(chat2, [], "alpha", "m", deps)).length === 0, "no docs → no retrieval");
}

{
  const { embeddings } = makeEmbedder();
  const deps = { embeddings, put: noopPut };
  // threshold filters non-matching; topK caps; budget caps.
  const docs = [semDoc("A", "alpha sentence. ".repeat(120))]; // >900 chars → several chunks
  const chat = { settings: { ...store.defaultChatSettings(), kbThreshold: 0.5, kbTopK: 2, kbBudget: 100000 } };
  const hits = await K.retrieveKB(chat, docs, "alpha", "m", deps);
  ok(hits.length === 2, "topK caps the number of excerpts (multi-chunk doc)");
  const chatLow = { settings: { ...store.defaultChatSettings(), kbThreshold: 1.1 } };
  ok((await K.retrieveKB(chatLow, [semDoc("A", "alpha")], "alpha", "m", deps)).length === 0, "threshold above max cosine → nothing");
  const chatBudget = { settings: { ...store.defaultChatSettings(), kbBudget: 1 } };
  ok((await K.retrieveKB(chatBudget, [semDoc("A", "alpha content that is long enough to cost tokens")], "alpha", "m", deps)).length === 0, "tiny token budget → nothing fits");
}

{
  const { embeddings } = makeEmbedder();
  // rerank reverses the cosine order.
  const rerank = async (q, texts, n) => texts.map((_, i) => ({ index: n - 1 - i, relevance_score: 1 }));
  const deps = { embeddings, rerank, put: noopPut };
  const docs = [semDoc("A", "alpha aaa"), semDoc("B", "alpha bbb")];
  const chat = { settings: { ...store.defaultChatSettings(), kbRerank: true, kbTopK: 2 } };
  const hits = await K.retrieveKB(chat, docs, "alpha", "m", deps);
  ok(hits.length === 2, "rerank path returns both");
  const noRerank = await K.retrieveKB({ settings: { ...store.defaultChatSettings(), kbRerank: false, kbTopK: 2 } }, docs, "alpha", "m", deps);
  ok(noRerank[0].name === "A" && hits[0].name === "B", "rerank reverses the cosine-tie ordering");
}

{
  // degradation: embeddings unavailable → [] (full-context still works elsewhere).
  const deps = { embeddings: async () => { throw new Error("403"); }, put: noopPut };
  const chat = { settings: { ...store.defaultChatSettings() } };
  ok((await K.retrieveKB(chat, [semDoc("A", "alpha")], "alpha", "m", deps)).length === 0, "embeddings failure degrades to no semantic block");
}

{
  // directory retrieval keeps per-file provenance in hits.
  const { embeddings } = makeEmbedder();
  const deps = { embeddings, put: noopPut };
  const dir = { id: "D", name: "Src", kind: "directory", fullContext: false, files: [{ path: "a.py", text: "alpha code" }, { path: "b.py", text: "beta code" }], chunks: [], embedModel: "" };
  const hits = await K.retrieveKB({ settings: { ...store.defaultChatSettings() } }, [dir], "alpha", "m", deps);
  ok(hits.length === 1 && hits[0].path === "a.py" && hits[0].name === "Src", "directory hit carries the source file path");
}

// ---------------------------------------------------------------- filesystem tree

{
  const files = [
    { path: "proj/src/a.py", text: "alpha a" },
    { path: "proj/src/b.py", text: "beta b" },
    { path: "proj/docs/readme.md", text: "gamma readme" },
    { path: "proj/top.txt", text: "top" },
  ];
  const tree = K.buildFileTree(files);
  ok(tree.some((n) => n.type === "dir" && n.name === "src"), "tree strips the shared root folder");
  ok(tree.some((n) => n.type === "file" && n.name === "top.txt"), "root file present");
  const src = tree.find((n) => n.name === "src");
  ok(src.rel === "src" && src.path === "proj/src", "node carries relative + original full path");
  ok(src.children.length === 2 && src.children.every((c) => c.type === "file"), "src children are the two files");
  ok(tree[0].type === "dir", "dirs sort before files");
  ok(K.treeChildren(files, "").length === tree.length, "treeChildren root = tree");
  ok(K.treeChildren(files, "src").length === 2, "treeChildren into src");
  ok(K.treeChildren(files, "docs")[0].name === "readme.md", "treeChildren into docs");
  ok(K.treeChildren(files, "nope").length === 0, "missing folder → empty");
  ok(K.treeNode(files, "src").path === "proj/src", "treeNode returns original prefix");
  ok(K.treeNode(files, "") === null, "treeNode root → null");
  ok(K.treeNode(files, "nope") === null, "treeNode missing → null");
  const flat = K.buildFileTree([{ path: "a.py", text: "x" }, { path: "b.py", text: "y" }]);
  ok(flat.length === 2 && flat.every((n) => n.type === "file"), "no shared folder → flat files");
}

// ---------------------------------------------------------------- rename / remove paths

{
  const files = [
    { path: "proj/src/a.py", text: "a" },
    { path: "proj/src/sub/c.py", text: "c" },
    { path: "proj/docs/d.md", text: "d" },
  ];
  const renamedFolder = K.renamePath(files, "proj/src", "proj/lib");
  ok(renamedFolder.some((f) => f.path === "proj/lib/a.py") && renamedFolder.some((f) => f.path === "proj/lib/sub/c.py"),
    "folder rename rewrites all descendant paths");
  ok(renamedFolder.some((f) => f.path === "proj/docs/d.md"), "unrelated files untouched by folder rename");
  const renamedFile = K.renamePath(files, "proj/src/a.py", "proj/src/z.py");
  ok(renamedFile.some((f) => f.path === "proj/src/z.py") && !renamedFile.some((f) => f.path === "proj/src/a.py"), "file rename");
  const removedFolder = K.removePath(files, "proj/src");
  ok(removedFolder.length === 1 && removedFolder[0].path === "proj/docs/d.md", "folder remove drops descendants only");
  const removedFile = K.removePath(files, "proj/src/a.py");
  ok(removedFile.length === 2 && !removedFile.some((f) => f.path === "proj/src/a.py"), "file remove drops just that file");
  ok(removedFile.some((f) => f.path === "proj/src/sub/c.py"), "file remove keeps sibling subfolder");
}

// ---------------------------------------------------------------- retrieval scoping (active dir)

{
  const { embeddings } = makeEmbedder();
  const deps = { embeddings, put: noopPut };
  const dir = { id: "D", name: "Src", kind: "directory", fullContext: false,
    files: [{ path: "Src/alpha/a.py", text: "alpha code" }, { path: "Src/beta/b.py", text: "beta code" }],
    chunks: [], embedModel: "" };
  const other = semDoc("Other", "alpha other doc");
  const chat = { settings: { ...store.defaultChatSettings() } };
  const hits = await K.retrieveKB(chat, [dir, other], "alpha", "m", deps, { docId: "D", prefix: "Src/alpha" });
  ok(hits.length === 1 && hits[0].path === "Src/alpha/a.py", "scope restricts to the active folder's chunks");
  const hits2 = await K.retrieveKB(chat, [dir, other], "alpha", "m", deps, { docId: "D", prefix: "" });
  ok(hits2.every((h) => h.name === "Src"), "doc-level scope excludes other documents");
  const hits3 = await K.retrieveKB(chat, [dir, other], "alpha", "m", deps, null);
  ok(hits3.some((h) => h.name === "Other"), "no scope retrieves across all attached docs");
}

// ---------------------------------------------------------------- eager embed at upload

{
  const { embeddings, calls } = makeEmbedder();
  const deps = { embeddings };
  const doc = semDoc("Upload", "alpha facts. " .repeat(120)); // multi-chunk
  await K.embedDoc(doc, "embed-A", deps);
  ok(doc.chunks.length > 1 && doc.chunks.every((c) => Array.isArray(c.vector)), "embedDoc fills every chunk vector at upload");
  ok(doc.embedModel === "embed-A", "embedDoc records the model");
  ok(calls.texts.length === doc.chunks.length, "embedDoc embeds all chunks in one batched call");
  // retrieval after eager embed re-embeds only the query
  const before = calls.texts.length;
  const chat = { settings: { ...store.defaultChatSettings() } };
  await K.retrieveKB(chat, [doc], "alpha", "embed-A", { embeddings, put: noopPut });
  ok(calls.texts.length === before + 1, "after eager upload embed, retrieval embeds only the query");
  // full-context (persistent) docs are skipped
  const full = { ...semDoc("Full", "alpha"), fullContext: true };
  const n = calls.texts.length;
  await K.embedDoc(full, "embed-A", deps);
  ok(calls.texts.length === n && full.chunks.length === 0, "full-context doc skips embedding");
  // empty doc
  const empty = semDoc("Empty", "   ");
  await K.embedDoc(empty, "embed-A", deps);
  ok(empty.chunks.length === 0 && empty.embedModel === "embed-A", "empty doc → no chunks, model recorded");
  // failure propagates (caller falls back to lazy)
  let threw = false;
  try { await K.embedDoc(semDoc("X", "alpha"), "m", { embeddings: async () => { throw new Error("403"); } }); } catch { threw = true; }
  ok(threw, "embedDoc throws on API failure (lazy fallback)");
}

console.log(`test_knowledge: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);