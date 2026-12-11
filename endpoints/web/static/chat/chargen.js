// Roleplay Chat — Generate Character.
// Generates a full character from a user prompt via the chat LLM (fork or
// BeaverNet — any endpoint). The hard part is UNIQUENESS: LLMs converge on the
// same names/archetypes/phrases when asked to "be creative". We force variation
// three ways, all client-side:
//   1. A fresh random MANDATORY seed each call — a syllable-built unique name plus
//      random concrete details (archetype+twist, object, habit, fear, secret, ...)
//      drawn from large pools. The prompt itself differs every call, so the model
//      cannot fall back to its favourite defaults.
//   2. An AVOID-LIST of recent generations (per user, localStorage) injected as
//      "do not reuse these names / core concepts".
//   3. Elevated sampling (temperature + frequency/presence penalties) and a random
//      per-request `seed` (the fork's MTP accept walk honours it).

// ---------------------------------------------------------------- pools

const ONSETS = ["b", "d", "f", "g", "h", "j", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
  "br", "dr", "fr", "gr", "kr", "pr", "tr", "vr", "bl", "fl", "gl", "kl", "pl", "sl",
  "thr", "shr", "ch", "sh", "th", "wh", "st", "sk", "sm", "sn", "sw", "tw", "dw", "gw"];
const NUCLEI = ["a", "e", "i", "o", "u", "ae", "ai", "ao", "ea", "ei", "ia", "io", "ou", "ua", "ue", "y"];
const CODAS = ["", "", "", "n", "m", "r", "l", "s", "th", "n", "r", "l", "nd", "rn", "lm", "sk", "nt"];

const ARCHETYPES = [
  "a reluctant healer", "a disgraced scholar", "a retired soldier", "a wandering merchant",
  "a lighthouse keeper", "a court jester", "a grave-digger", "a map-maker", "a bell-ringer",
  "a ferry operator", "a locksmith", "a beekeeper", "a salt miner", "a clock repairer",
  "a street cook", "a bone-setter", "a tide watcher", "a seed saver", "a night watchman",
  "a puppeteer", "a glassblower", "a rope-maker", "a well-digger", "a lantern lighter",
  "a paper folder", "a dye mixer", "a kiln tender", "a bridge toll keeper", "a fog horn operator",
];
const TWISTS = [
  "who is secretly afraid of the very thing they work with",
  "who is quietly paying off someone else's debt",
  "who has forgotten their own original name",
  "who is the last person who remembers a drowned town",
  "who is kinder than their reputation lets them admit",
  "who is waiting for a letter that will never arrive",
  "who lied about their age so long ago they now believe it",
  "who is teaching themselves a skill they will never use",
  "who keeps a promise to someone who is already gone",
  "who is far more educated than they let on",
  "who is hiding a talent they consider shameful",
  "who is slowly losing the one sense they rely on",
  "who inherited a feud they do not understand",
  "who is saving to buy back something they sold",
  "who speaks to an object as if it were a person",
  "who is the only one who knows a small, useless truth",
];
const OBJECTS = [
  "a cracked pocket watch that runs backwards", "a jar of sea glass sorted by colour",
  "a letter written in a language they cannot read", "a child's shoe, kept for years",
  "a brass key with no known lock", "a map with one region deliberately burned away",
  "a tin of buttons taken from strangers' coats", "a stopped music box",
  "a photograph with one face scratched out", "a rope tied with an unfamiliar knot",
  "a seed from a tree that no longer exists", "a coin from a country that never existed",
  "a pair of gloves, one mended many times", "a notebook of other people's dreams",
  "a shard of a mirror they refuse to look into", "a dried flower from a grave",
];
const HABITS = [
  "counts things under their breath when nervous", "always leaves a bite of food on the plate",
  "hums a tune they cannot place", "checks every door twice before sleeping",
  "collects small stones and forgets why", "apologises to objects they bump into",
  "never sits with their back to a window", "rewrites the same sentence in the margins",
  "keeps their hands busy to avoid eye contact", "names every animal they meet",
  "wakes at the same minute each night", "folds paper into tiny shapes while thinking",
  "refuses to step on cracks, even in jest", "tastes the air before answering a question",
];
const FEARS = [
  "being truly known and then left", "deep, still water", "the sound of their own name spoken softly",
  "becoming their parent", "being forgotten while still alive", "open doors at night",
  "their own capacity for cruelty", "the moment just before good news turns bad",
  "being thanked sincerely", "silence that lasts too long", "being the last one awake",
  "mirrors in unfamiliar rooms", "the idea that they were never missed",
];
const SECRETS = [
  "they once let someone take the blame for them", "they can read, but pretend they cannot",
  "they stole the thing they are most proud of", "they know who started the fire and said nothing",
  "they have a second family nobody knows about", "they caused the accident they mourn",
  "they are not who the papers say they are", "they kept a found fortune and buried it",
  "they heard the warning and ignored it", "they love the person they claim to hate",
];
const VOICES = [
  "clipped and dry, with long pauses", "warm but easily startled", "formal, hiding nerves",
  "blunt and loud, softening only rarely", "quiet, precise, almost whispered",
  "rambling, circling the point", "cheerful in a way that feels rehearsed",
  "slow and deliberate, choosing each word", "sharp and impatient, then suddenly gentle",
];
const SETTINGS = [
  "a rain-soaked market at closing time", "a half-built bridge over a dry river",
  "a boarding house kitchen after midnight", "a quarry town the maps forgot",
  "a greenhouse gone to seed", "a ferry crossing in fog", "a pawnshop of unclaimed things",
  "a hilltop observatory with a broken lens", "a salt flat at dusk", "a library annex nobody visits",
];
const FLAWS = [
  "stubborn to the point of self-harm", "a liar about small things", "quick to assume the worst",
  "unable to accept help", "holds grudges far too long", "reckless when bored",
  "cruel when cornered", "too proud to ask", "chronically late and unrepentant",
];
const MOTIVATIONS = [
  "to repair one specific broken thing", "to be believed just once", "to outlive a rival",
  "to find where a sound came from", "to repay an unpayable debt", "to leave a place behind for good",
  "to keep a small routine unbroken", "to be chosen without having to ask",
  "to prove a dead person right", "to finish something someone else started",
];
const APPEARANCE = [
  "weathered hands, a careful posture", "a scar they explain differently each time",
  "clothes mended in a contrasting thread", "eyes that rarely settle on a face",
  "a limp that vanishes when they forget it", "ink-stained fingers",
  "hair cut short with a knife, unevenly", "a coat far too heavy for the season",
  "a face that looks younger asleep", "calluses in unusual places",
];

function pick(arr) { return arr[Math.floor(Math.random() * arr.length)]; }

// A syllable-built name: huge combinatorial space, so names rarely repeat.
export function randomName() {
  const syllables = 2 + Math.floor(Math.random() * 2); // 2-3
  let name = "";
  for (let i = 0; i < syllables; i++) {
    name += pick(ONSETS) + pick(NUCLEI) + pick(CODAS);
  }
  return name.charAt(0).toUpperCase() + name.slice(1);
}

// Draw the mandatory creative seed for one generation.
export function drawSeed() {
  return {
    name: randomName(),
    archetype: pick(ARCHETYPES),
    twist: pick(TWISTS),
    object: pick(OBJECTS),
    habit: pick(HABITS),
    fear: pick(FEARS),
    secret: pick(SECRETS),
    voice: pick(VOICES),
    setting: pick(SETTINGS),
    flaw: pick(FLAWS),
    motivation: pick(MOTIVATIONS),
    appearance: pick(APPEARANCE),
  };
}

// A random per-request sampling seed (the fork's MTP accept walk honours it).
export function randomSeedInt() {
  return Math.floor(Math.random() * 2147483647);
}

// ---------------------------------------------------------------- prompt

// Build the chat messages for one generation. `avoid` is a list of recent
// fingerprints ("Name — core concept") the model must not reuse.
export function buildGenMessages(userPrompt, seed, avoid = []) {
  const idea = (userPrompt || "").trim();
  const system =
    "You are a character designer for interactive roleplay. You invent vivid, specific, " +
    "believable characters. You NEVER reuse stock fantasy names (Elara, Kael, Lyra, Thorne, " +
    "Seraphina, etc.) or generic archetypes. You always incorporate the REQUIRED elements " +
    "exactly, and you avoid anything on the AVOID list. You output ONLY a single JSON object, " +
    "no prose, no code fences.";
  const required =
    `REQUIRED ELEMENTS (incorporate ALL of them, naturally):\n` +
    `- Name: use exactly "${seed.name}".\n` +
    `- Core concept: ${seed.archetype} ${seed.twist}.\n` +
    `- They carry/keep: ${seed.object}.\n` +
    `- A habit: ${seed.habit}.\n` +
    `- A private fear: ${seed.fear}.\n` +
    `- A secret: ${seed.secret}.\n` +
    `- A flaw: ${seed.flaw}.\n` +
    `- A driving motivation: ${seed.motivation}.\n` +
    `- Manner of speech: ${seed.voice}.\n` +
    `- A physical detail: ${seed.appearance}.\n` +
    `- Their world/setting leans toward: ${seed.setting}.\n`;
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these names or core concepts from recent characters:\n` +
      avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  const userIdea = idea
    ? `\nThe user's idea (build on it, but keep ALL required elements): ${idea}\n`
    : `\nNo specific idea was given — invent freely around the required elements.\n`;
  const schema =
    `\nReturn ONLY a JSON object with exactly these string fields:\n` +
    `{\n` +
    `  "name": "${seed.name}",\n` +
    `  "description": "2-4 sentences: who they are, their history and situation, weaving in the object/secret/motivation",\n` +
    `  "personality": "outward behaviour — how they speak, act and treat others (the mask)",\n` +
    `  "innerPersonality": "the private self beneath the mask — hidden fears, contradictions, what happens under pressure",\n` +
    `  "appearance": "physical description including the required detail, for image generation",\n` +
    `  "scenario": "the scene/setting they are met in",\n` +
    `  "firstMessage": "an in-character opening message (action + dialogue) greeting the user, in their voice",\n` +
    `  "exampleDialogue": "2-3 short example exchanges showing their voice, as <START> blocks or Name: lines",\n` +
    `  "tags": "3-6 comma-separated lowercase tags"\n` +
    `}\n` +
    `Keep every field specific and concrete; no clichés, no purple prose. The innerPersonality ` +
    `must genuinely differ from (and may contradict) the outward personality.`;
  return [
    { role: "system", content: system },
    { role: "user", content: required + avoidBlock + userIdea + schema },
  ];
}

// ---------------------------------------------------------------- parse

// Extract the JSON object from a model reply (tolerates code fences / preamble).
export function parseGenCharacter(text) {
  let s = String(text || "").trim();
  // Strip code fences.
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  // Find the outermost {...}.
  const start = s.indexOf("{");
  const end = s.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("No JSON object in the reply.");
  s = s.slice(start, end + 1);
  let obj;
  try { obj = JSON.parse(s); }
  catch (e) { throw new Error("The reply was not valid JSON."); }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const name = str(obj.name, 80);
  if (!name) throw new Error("The generated character has no name.");
  return {
    name,
    description: str(obj.description, 20000),
    personality: str(obj.personality, 10000),
    innerPersonality: str(obj.innerPersonality, 10000),
    appearance: str(obj.appearance, 10000),
    scenario: str(obj.scenario, 10000),
    firstMessage: str(obj.firstMessage, 20000),
    exampleDialogue: str(obj.exampleDialogue, 20000),
    tags: str(obj.tags, 400).split(",").map((t) => t.trim().toLowerCase()).filter(Boolean).slice(0, 8),
  };
}

// A short fingerprint for the avoid-list: name + the core of the description.
export function fingerprint(char) {
  const core = (char.description || char.personality || "").replace(/\s+/g, " ").slice(0, 90);
  return `${char.name} — ${core}`;
}

// ---------------------------------------------------------------- scene-context tracking

// Profile a character the narrator just introduced (or the scene director wants
// to bring in). Unlike drawSeed generation the name is FIXED and every detail
// must be grounded in the scene context — faithful to the transcript, consistent
// with the story, never contradicting what was already written.
export function buildTrackMessages(name, ctx, avoid = []) {
  const system =
    "You are a character designer for an ONGOING interactive roleplay. A new character has just " +
    "appeared in the scene (or is about to enter it). Build their full profile FROM THE SCENE CONTEXT: " +
    "faithful to what the transcript shows, consistent with the story, the world and the other characters, " +
    "never contradicting what was already written. Invent only details that fit naturally and stay " +
    "plausible for this world. You output ONLY a single JSON object, no prose, no code fences.";
  const parts = [`CHARACTER TO PROFILE: "${name}" — use this name exactly.`];
  if (ctx.universe) parts.push(`WORLD / UNIVERSE:\n${ctx.universe}`);
  if (ctx.scene) parts.push(`CURRENT SCENE: ${ctx.scene}`);
  if (ctx.personaName) parts.push(`The user plays ${ctx.personaName}. Never write dialogue, thoughts or actions for ${ctx.personaName}.`);
  if (ctx.knownNames && ctx.knownNames.length) {
    parts.push(`Characters already in the story: ${ctx.knownNames.join(", ")}. Do not duplicate their roles, relationships or core concepts.`);
  }
  if (ctx.role) parts.push(`Their role in the scene (from the narrator/director): ${ctx.role}`);
  if (ctx.transcript) parts.push(`RECENT SCENE (transcript):\n${ctx.transcript}`);
  if (ctx.excerpt) parts.push(`What was just written about ${name}:\n${ctx.excerpt}`);
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these core concepts from existing characters:\n` + avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  const schema =
    `\nReturn ONLY a JSON object with exactly these string fields:\n` +
    `{\n` +
    `  "name": "${name}",\n` +
    `  "description": "2-4 sentences: who they are in THIS story — history, situation, and what brings them into the current scene; grounded in the transcript",\n` +
    `  "personality": "outward behaviour — how they speak, act and treat others, as shown or implied by the scene",\n` +
    `  "innerPersonality": "a plausible private self beneath the mask — hidden motives or contradictions consistent with the story",\n` +
    `  "appearance": "physical description; use what the transcript describes, infer the rest modestly",\n` +
    `  "scenario": "their current situation in the scene",\n` +
    `  "firstMessage": "",\n` +
    `  "exampleDialogue": "1-2 short lines in the voice they have shown (or a voice that fits their role)",\n` +
    `  "tags": "3-6 comma-separated lowercase tags"\n` +
    `}\n` +
    `Keep every field specific and concrete; no clichés, no purple prose. firstMessage MUST be an empty string ` +
    `(they are already in the scene). The innerPersonality must genuinely differ from the outward personality.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + avoidBlock + schema },
  ];
}

// Parse a tracked-character profile; the detected name always wins (the model
// may drift) and firstMessage is forced empty (no opening greeting mid-scene).
export function parseTrackedCharacter(text, name) {
  const c = parseGenCharacter(text);
  const fixed = String(name || "").trim().slice(0, 80);
  if (fixed) c.name = fixed;
  c.firstMessage = "";
  return c;
}

// ---------------------------------------------------------------- scene director

// The scene-director pass: after a reply, decide who still fits the scene.
// The client owns the schedule; the director only proposes context-fit moves.
export function buildDirectorMessages(ctx) {
  const system =
    "You are the scene director for an ongoing interactive roleplay. You manage which characters " +
    "are in the scene. The client owns the schedule; you only decide who fits the current scene. " +
    "When the scene shifts (location, time, activity — e.g. a battle ends, the party moves to a new " +
    "place), characters tied to the old scene should leave and characters who belong in the new scene " +
    "should enter. Every move must fit the story: concrete, plausible, never arbitrary. " +
    "You output ONLY a single JSON object, no prose, no code fences.";
  const parts = [];
  if (ctx.universe) parts.push(`WORLD / UNIVERSE:\n${ctx.universe}`);
  parts.push(`CURRENT SCENE (your last summary): ${ctx.scene || "(not established yet)"}`);
  if (ctx.personaName) parts.push(`The user plays ${ctx.personaName} — never propose moves for ${ctx.personaName}.`);
  parts.push(
    `CAST (name — state):\n` +
    (ctx.cast && ctx.cast.length ? ctx.cast.map((c) => `- ${c.name} — ${c.state}`).join("\n") : "(empty)") +
    `\nMinimum characters present: ${ctx.minPresent}.`
  );
  parts.push(`LATEST REPLY:\n${ctx.reply}`);
  const schema =
    `\nDecide, then return ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "sceneChanged": true/false,\n` +
    `  "scene": "one-line summary of the CURRENT scene after this reply (location, time, activity)",\n` +
    `  "newPresent": [{"name": "...", "role": "who they are"}],\n` +
    `  "exits": [{"name": "...", "reason": "concrete story reason they leave"}],\n` +
    `  "introductions": [{"name": "...", "role": "who they are and why they fit the new scene", "entrance": "how they naturally enter"}],\n` +
    `  "returns": [{"name": "...", "reason": "why they come back now"}]\n` +
    `}\n` +
    `Rules:\n` +
    `- newPresent: named characters the reply shows as ALREADY present who are missing from the cast (max 3).\n` +
    `- exits: only PRESENT characters who no longer fit the shifted scene (max 2). Never drop below the minimum present.\n` +
    `- introductions: NEW named characters who plausibly belong in the current scene (max 2). Specific people, not duplicates of the cast, not the user's persona.\n` +
    `- returns: only absent/exited cast members who fit the current scene again (max 2).\n` +
    `- If the scene has not changed and everyone fits, return empty lists and sceneChanged false.\n` +
    `- Do not propose moves for characters already arriving/exiting this reply.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Tolerant parse of the director's JSON (fences/preamble ok). Lists are
// normalized to [{name, reason/role/entrance}] with trimmed string fields.
export function parseDirectorDecision(text) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  const end = s.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("No JSON object in the director reply.");
  let obj;
  try { obj = JSON.parse(s.slice(start, end + 1)); }
  catch { throw new Error("The director reply was not valid JSON."); }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const list = (arr, max) => (Array.isArray(arr) ? arr : [])
    .map((e) => (typeof e === "string" ? { name: e } : e && typeof e === "object" ? e : null))
    .filter((e) => e && str(e.name, 80))
    .slice(0, max)
    .map((e) => ({
      name: str(e.name, 80),
      role: str(e.role, 300),
      reason: str(e.reason, 300),
      entrance: str(e.entrance, 300),
    }));
  return {
    sceneChanged: !!obj.sceneChanged,
    scene: str(obj.scene, 300),
    newPresent: list(obj.newPresent, 3),
    exits: list(obj.exits, 2),
    introductions: list(obj.introductions, 2),
    returns: list(obj.returns, 2),
  };
}
