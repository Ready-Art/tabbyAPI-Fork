// Roleplay Chat — ISEKAI mode (pure engine, Node-testable).
// A text-adventure system in the spirit of the CYOA/RPG setups: the player is
// torn from an ordinary life and dropped into a preset world at a moment of
// extreme peril, with amnesia (their name survives), a latent superpower that
// awakens only in dire need, and a cruel fate that strikes roughly 1 in N
// actions. The client rolls world/power/chaos; the model runs the story. The
// lead is ALWAYS the user's persona (name + description) — never a preset
// character.
//
// Cache contract (same as CYOA/gacha): the setup block is STABLE prefix text
// (fixed at setup; editing it is an explicit re-prefill). Mutable state — the
// power reveal above all — rides the ephemeral depth-0 note (isekaiStateNote),
// never the system prefix. Health/inventory bookkeeping composes with the RPG
// sheet (defaultIsekaiRpg) when RPG mode is off.

import { randomInt } from "./dice.js?v=20270102b";

// The preset worlds. "Random World" = an original world the model invents.
export const WORLDS = [
  { name: "Marvel", note: "The Marvel Universe: superheroes, mutants, Avengers and cosmic threats. Canon characters act by their established personalities and power levels." },
  { name: "Pokemon", note: "The Pokémon world: trainers, gyms, wild Pokémon and criminal teams. Battles follow type logic; Pokémon are companions with personalities of their own." },
  { name: "DC Universe", note: "The DC Universe: Gotham, Metropolis, the Justice League and their rogues. Canon personalities and power levels; metas and gadgets alike." },
  { name: "High School DxD", note: "The High School DxD world: devils, angels and fallen angels, Sacred Gears, peerages and Rating Games. Supernatural politics with real lethality." },
  { name: "Worm", note: "Earth Bet (Worm/Parahumans): capes and shards, the PRT and Protectorate, Endbringers and the Slaughterhouse Nine. Grim, tactical; powers come with trauma and conflict." },
  { name: "Fate/Stay Night", note: "The Fate/stay night world: the Holy Grail War, Masters and Servants, magecraft and the Clock Tower. Servants are legendary heroes with classes and Noble Phantasms." },
  { name: "Neon Genesis Evangelion", note: "The Evangelion world: Tokyo-3, NERV, Evas and Angels, AT fields and sync ratios, SEELE's conspiracies. Apocalyptic and psychological." },
  { name: "Trigun", note: "The Trigun universe: the Gunsmoke desert planet, gunslingers, Plants, bounty hunters and insurance agents. Frontier sci-fi with a western soul." },
  { name: "Bleach", note: "The Bleach world: Soul Society, Hollows, Shinigami and zanpakutō, Quincy and spiritual pressure. The living world and the afterlife collide." },
  { name: "Star Wars", note: "The Star Wars galaxy: the Force, Jedi and Sith, blasters and hyperspace, canon species, planets and factions." },
  { name: "One Punch Man", note: "The One Punch Man world: Z-City, the Hero Association, monsters and S-Class heroes. Absurd power scale played straight; comedy under real danger." },
  { name: "Random World", note: "An original world of your invention — no existing franchise. Define its rules, powers and dangers through the opening and the play." },
];

// The latent powers. Exactly one is assigned; it stays unknown to the player
// until a moment of dire need awakens it (the reveal is tracked ephemerally).
export const POWERS = [
  { name: "Super Strength", note: "shattering force — impossible lifts, crushing blows, leaps that cross streets" },
  { name: "Super Speed", note: "burst velocity — movement and reflexes faster than the eye can track" },
  { name: "Invulnerability", note: "an unbreakable body — blades, fire and impact fail to harm" },
  { name: "Invisibility", note: "unseen — light and attention slide off them" },
  { name: "Flight", note: "skybound — gravity releases its hold" },
];

export function worldNote(name) {
  const w = WORLDS.find((x) => x.name.toLowerCase() === String(name || "").toLowerCase());
  return w ? w.note : "";
}

export function powerNote(name) {
  const p = POWERS.find((x) => x.name.toLowerCase() === String(name || "").toLowerCase());
  return p ? p.note : "";
}

export function rollWorld(rng) {
  return WORLDS[randomInt(WORLDS.length, rng) - 1].name;
}

export function rollPower(rng) {
  return POWERS[randomInt(POWERS.length, rng) - 1].name;
}

// Chaos odds: 1 in N sent actions strikes (0 = off). Clamped so imported or
// hand-edited records stay sane.
export function clampChance(v) {
  const n = Math.round(Number(v));
  return Number.isFinite(n) ? Math.max(0, Math.min(1000, n)) : 100;
}

export function defaultIsekai(rng) {
  return {
    enabled: true,
    world: rollWorld(rng),
    power: rollPower(rng),
    powerRevealed: false,
    revealMoment: "",
    amnesia: true,
    chaosChance: 100,
    identity: "",
    goal: "",
  };
}

// The isekai-flavored RPG sheet armed when RPG mode is off: Health with
// visceral stakes semantics; inventory/quests/NPCs fill in as the story
// establishes them. The existing RPG engine pass bookkeeps it unchanged.
export function defaultIsekaiRpg(uid) {
  return {
    enabled: true,
    stats: [
      { id: uid(), name: "Health", kind: "pool", cur: 100, max: 100,
        meaning: "Physical condition — the stakes are real. Above 75%: battered but able. 40-75%: wounded — pain, blood, slowed. 15-40%: badly wounded — desperate, fading, every exertion dangerous. Below 15%: critical — collapse risk, death approaching. 0: downed and dying; narrate incapacitation, death only if the story earns it." },
    ],
    quests: [], inventory: [], npcs: [], log: [],
  };
}

// ---------------------------------------------------------------- opening

// The ⚡ Begin generation: one JSON reply carrying the in-world identity, the
// starting goal and the opening scene itself. ctx: { world, power, amnesia,
// personaName, personaDesc }.
export function buildIsekaiOpeningMessages(ctx) {
  const system =
    "You are the game engine of an isekai text adventure. You write the opening scene: the player, " +
    "an ordinary person torn from their world, is dropped into a moment of extreme peril in a strange " +
    "world and must fight for their life. You output ONLY a single JSON object, no prose, no code fences.";
  const name = ctx.personaName || "the player";
  const parts = [];
  parts.push(`WORLD: ${ctx.world}. ${worldNote(ctx.world)}`);
  parts.push(
    `THE PLAYER: ${name}${ctx.personaDesc ? " — " + ctx.personaDesc : ""}. ` +
    `Their real name is ${name} — use it; never invent a different name for them. ` +
    `They were a completely normal human until this moment.`
  );
  if (ctx.amnesia) {
    parts.push(
      `AMNESIA: ${name} remembers their name and nothing of their past life. They do not know this world. ` +
      `Never tell them what their character should not know — understanding grows through play.`
    );
  }
  parts.push(
    `LATENT POWER: ${name} has ${ctx.power} (${powerNote(ctx.power)}) but does NOT know it. ` +
    `Do NOT reveal, name or hint at it in the opening — it awakens later, in a moment of dire need.`
  );
  parts.push(
    `TASK: write the opening. Drop ${name} into a random moment of EXTREME PERIL in this world — ` +
    `immediate, intense, visceral danger they must fight to survive. Give them an in-world identity ` +
    `(who they are here and how they arrived) and a concrete starting goal. The peril is never sexual ` +
    `and includes no sexual content. Rich sensory detail; name every NPC and give each their own motive. ` +
    `Never write ${name}'s dialogue, thoughts, actions or decisions. Third person present tense. ` +
    `End at the instant ${name} must act or speak.`
  );
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "identity": "one line — who the player is in this world and how they arrived",\n` +
    `  "goal": "one line — their concrete immediate starting goal",\n` +
    `  "opening": "the opening scene, ~400-700 words, ending where the player must act"\n` +
    `}`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Decode a JSON string field's raw body (handles the usual escapes; tolerant
// of a truncated tail so a token-limited reply still yields its opening).
function decodeRaw(raw) {
  try { return JSON.parse('"' + raw + '"'); }
  catch {
    return String(raw)
      .replace(/\\n/g, "\n").replace(/\\t/g, "\t").replace(/\\r/g, "\r")
      .replace(/\\"/g, '"').replace(/\\\\/g, "\\");
  }
}

function fieldOf(s, key) {
  const m = new RegExp(`"${key}"\\s*:\\s*"((?:[^"\\\\]|\\\\.)*)"`).exec(s);
  return m ? decodeRaw(m[1]) : "";
}

// Truncated-value salvage: everything after the key's opening quote, with any
// dangling close syntax stripped (the reply hit the token limit mid-string).
function tailOf(s, key) {
  const m = new RegExp(`"${key}"\\s*:\\s*"`).exec(s);
  if (!m) return "";
  let raw = s.slice(m.index + m[0].length);
  raw = raw.replace(/"\s*}\s*```?\s*$/, "").replace(/"\s*$/, "");
  return decodeRaw(raw);
}

export function parseIsekaiOpening(text) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj = null;
  let partial = false;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    partial = true;
    obj = {
      identity: fieldOf(s, "identity"),
      goal: fieldOf(s, "goal"),
      opening: fieldOf(s, "opening") || tailOf(s, "opening"),
    };
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const identity = str(obj.identity, 300);
  const goal = str(obj.goal, 300);
  const opening = str(obj.opening, 20000);
  if (!opening) throw new Error("The reply has no opening scene.");
  return { identity, goal, opening, partial };
}

// ---------------------------------------------------------------- power reveal

// The post-reply reveal check: did the latent power just awaken in dire need?
// Runs only while the power is unrevealed; one short JSON reply. ctx: { power,
// personaName, transcript }.
export function buildIsekaiRevealMessages(ctx) {
  const system =
    "You are the game engine of an isekai text adventure. The player has a latent superpower they do " +
    "not know about. After each exchange you decide ONLY whether that power has just awakened. You " +
    "output ONLY a single JSON object, no prose, no code fences.";
  const parts = [];
  parts.push(`THE LATENT POWER: ${ctx.power} — ${powerNote(ctx.power)}.`);
  parts.push(
    `AWAKENING means: the power visibly manifests to save the player in a moment of dire need, and the ` +
    `player becomes aware of it (or the scene makes it unmistakable). Subtle hints, near-misses, ` +
    `unexplained luck or another character's power do NOT count.`
  );
  if (ctx.personaName) parts.push(`The player is ${ctx.personaName}.`);
  parts.push(`LATEST EXCHANGE (the only source of evidence):\n${ctx.transcript}`);
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "revealed": true/false,\n` +
    `  "moment": "one line describing the awakening, or empty when revealed is false"\n` +
    `}`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Tolerant parse: garbage or an empty reply means "not revealed" — the check
// is best-effort and must never break the reply or spam errors.
export function parseIsekaiReveal(text) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  const end = s.lastIndexOf("}");
  if (start >= 0) {
    const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
    try {
      const obj = JSON.parse(cand);
      return {
        revealed: obj.revealed === true,
        moment: String(obj.moment == null ? "" : obj.moment).trim().slice(0, 300),
      };
    } catch { /* fall through to the regex salvage */ }
  }
  const m = /"revealed"\s*:\s*(true|false)/.exec(s);
  if (m) {
    const mm = /"moment"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(s);
    return { revealed: m[1] === "true", moment: mm ? decodeRaw(mm[1]).slice(0, 300) : "" };
  }
  return { revealed: false, moment: "" };
}

// ---------------------------------------------------------------- chaos fate

// The binding chaos event, committed right after the user's action when the
// client's 1-in-N roll hits (the dice-message pattern: append-only history,
// self-contained directive, no system-prompt change). `roll` is the raw dN
// result (always 1 on a hit); `attempt` is the action text.
export function chaosMessage(n, roll, attempt = "") {
  const label = String(attempt || "").trim().slice(0, 500);
  const lines = [`[Fate roll: 1d${n} = ${roll} — CHAOS STRIKES]`];
  if (label) lines.push(`The user attempted: ${label}`);
  lines.push(
    "Fate turns cruel: something extremely chaotic and dramatic happens in a really unfortunate way — " +
    "a world-appropriate twist that makes the situation dramatically worse (an ambush, a betrayal, a " +
    "collapse, a predator's attention, a backfire). It is never sexual. Whatever happens, keep the story " +
    "moving: the player must still have a choice — fight, flee, bargain or endure. This outcome is binding " +
    "fate: do not overturn, soften or renegotiate it. Never mention dice, rolls, probability or game " +
    "mechanics; show it through the story only."
  );
  return {
    id: "chaos-" + Date.now() + "-" + Math.random().toString(36).slice(2, 10),
    role: "user",
    kind: "dice",
    content: lines.join("\n"),
    ts: Date.now(),
    roll: { die: n, count: 1, mod: 0, rolls: [roll], total: roll, dc: null, outcome: "chaos" },
  };
}

// ---------------------------------------------------------------- prompt blocks

// STABLE system-prefix block (like the CYOA build / gacha pull): the setup is
// fixed at creation; editing it is an explicit re-prefill. The reveal state is
// deliberately ABSENT here — it rides isekaiStateNote so awakening never
// re-prefills the chat. `m` expands template macros (persona/character refs).
export function isekaiSystemBlock(chat, persona, m = (t) => t) {
  const ik = chat && chat.isekai;
  if (!ik || !ik.enabled) return "";
  const name = persona && persona.name ? persona.name : "the player";
  const lines = [];
  lines.push(
    `Genre: isekai text adventure. ${name} was an ordinary person torn from their world and dropped into ` +
    `${ik.world}. ${worldNote(ik.world)}`
  );
  if (ik.amnesia) {
    lines.push(
      `Amnesia: ${name} remembers their name and nothing of their past life. The world is unknown to them — ` +
      `never tell them what their character should not know; understanding grows through play.`
    );
  }
  if (ik.identity) lines.push(`In-world identity: ${m(ik.identity)}`);
  if (ik.goal) lines.push(`Starting goal: ${m(ik.goal)}`);
  lines.push(
    `Latent power: ${name} HAS ${ik.power} (${powerNote(ik.power)}) but does not know it. It awakens only in ` +
    `a moment of dire need. Whether it has awakened is tracked in the game-state note: until then never name, ` +
    `hint or explain it; once revealed, ${name} knows it and may wield it.`
  );
  lines.push(
    `You play EVERY ally, enemy, creature and NPC — each with their own motives, personality and quirks. ` +
    `Never speak, act or decide for ${name}.`
  );
  lines.push(
    `Stakes are real: by their choices ${name} can be maimed or killed; narrate consequences viscerally. ` +
    `Peril and violence are never sexual.`
  );
  lines.push(
    `Run the game: move the plot forward creatively and unpredictably; surprise the player; rich sensory ` +
    `scene detail; dramatic, prolonged fights unless the player says otherwise; occasional puzzles with a ` +
    `definite solution; suggest next actions when asked. When the player asks a question, answer it without ` +
    `advancing the story.`
  );
  return lines.join("\n");
}

// EPHEMERAL depth-0 state note (like rpgStateNote/patronNote): appended to the
// final user message by buildRequest, never persisted, never in the system
// prefix. Carries the mutable state — above all the power reveal.
export function isekaiStateNote(chat) {
  const ik = chat && chat.isekai;
  if (!ik || !ik.enabled) return "";
  const bits = [`world: ${ik.world}`];
  if (ik.identity) bits.push(`identity: ${ik.identity}`);
  if (ik.goal) bits.push(`goal: ${ik.goal}`);
  bits.push(ik.powerRevealed
    ? `power REVEALED: the player knows they have ${ik.power}${ik.revealMoment ? " (awakened: " + ik.revealMoment + ")" : ""} — let them wield it; the latent-power restriction is lifted`
    : `power LATENT: ${ik.power} is still unknown to the player — it may only surface in dire need; never name or hint it`);
  if (ik.amnesia) bits.push("amnesia: they remember only their name");
  return `[Isekai state — ${bits.join(". ")}.]`;
}
