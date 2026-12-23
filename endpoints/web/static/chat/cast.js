// Roleplay Chat — Scene Cast: characters that join and leave the scene.
// Port of the ReadyArt Synthetic Dataset Generator's Scene Cast design
// (docs/scene-cast.md, v14.3) to the interactive chat client.
//
// The one idea: THE CLIENT OWNS THE CAST. The schedule is computed before
// any request; the model only narrates the transitions. Everything here is
// pure browser-side logic, so it works with ANY chat endpoint (the fork
// server or BeaverNet) — no server support required.
//
// Cache contract: the cast note is EPHEMERAL and ALWAYS depth0 — appended
// to the final user message at request-build time, never persisted into
// history, never in the system prompt. The raw history (including the raw
// user message) stays a valid cached prefix; only the note's own tail tokens
// are ever recomputed. Two replies with no transition produce byte-identical
// notes (no slot counters), and every normal turn stays a strict prefix
// extension.

export const CAST_STATES = ["absent", "arriving", "present", "exiting", "exited"];

export const DEFAULT_EXIT_GUIDANCE = [
  "has somewhere to be and says so plainly before going",
  "leaves without explanation, and the silence afterwards says it for them",
  "is called away by someone at the door and does not come back",
  "gets what they came for and simply stops being interested",
  "is sent away by one of the others, not by the user",
  "leaves in anger and slams something on the way out",
  "finishes what they were doing, tidies up, and walks out mid-sentence",
  "is already halfway out when the reply begins, and does not turn around",
];

export const DEFAULT_ARRIVAL_GUIDANCE = [
  "comes in from the street and does not apologise for it",
  "was already in the building and finally shows up",
  "is brought in by one of the characters already present",
  "arrives late and has to explain themselves",
  "lets themselves in and waits to be noticed",
  "interrupts something already in progress",
];

export function defaultSceneCast() {
  return {
    enabled: false,
    shape: "minimal",        // minimal | churn | none
    minPresent: 2,
    maxChurn: 2,             // churn only
    maxDeferrals: 1,
    maxRounds: 2,            // continuity fix retries before keeping + flagging
    exitDetection: "always", // evidence | name | always (default: always)
    joinSlot: 0,             // 0 = automatic
    exitSlot: 0,             // 0 = automatic
    horizon: 8,              // expected replies from the schedule's start
    exitGuidance: [],        // empty = built-in defaults
    arrivalGuidance: [],
    allowCutaway: false,
    autoTrack: false,        // track new characters the narrator introduces
    autoProfile: true,       // autoTrack: generate full profiles from scene context
    sceneShift: false,       // autoTrack: scene-director dynamics (context-fit exits/intros)
  };
}

// ---------------------------------------------------------------- plan

function hashStr(s) {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
  return Math.abs(h);
}

// Automatic anchors over the horizon: arrival around the first third,
// departure around halfway (short scenes get one extra reply of aftermath).
function autoAnchors(horizon) {
  const join = Math.max(2, Math.round(horizon / 3));
  let exit = Math.ceil(horizon / 2) + (horizon <= 6 ? 1 : 0);
  exit = Math.min(exit, horizon - 1);
  return { join: Math.min(join, horizon - 1), exit: Math.max(2, exit) };
}

// Build the cast plan. `start` is the NEXT assistant reply number (1-based).
// Returns {plan: {name: {enter, exit}}, feasible, reason}. enter 0 = present
// from the start; exit null = never leaves. Slots are absolute reply numbers.
export function buildPlan(names, sc, start) {
  const plan = {};
  for (const n of names) plan[n] = { enter: 0, exit: null };
  const horizon = Math.max(4, Math.min(200, Math.round(sc.horizon || 8)));
  const minPresent = Math.max(1, Math.round(sc.minPresent || 2));
  const spare = names.length - minPresent;
  if (!sc.enabled || sc.shape === "none" || names.length < 2) {
    return { plan, feasible: false, reason: names.length < 2 ? "fewer than 2 characters" : "disabled" };
  }
  if (spare < 1) {
    return { plan, feasible: false, reason: `${names.length} character(s), min_present=${minPresent} — no join or leave is possible in this scene` };
  }
  const anchors = autoAnchors(horizon);
  const rel = (r) => start + r - 1; // relative reply -> absolute slot
  const clampJoin = (s) => Math.max(start + 1, Math.min(s, rel(horizon - 1)));
  const clampExit = (s) => Math.max(start, Math.min(s, rel(horizon - 1)));

  // Who starts absent (joiners) and who may leave. The first character is
  // the anchor and stays; joiners are taken from the end of the cast list.
  const joiners = names.slice(Math.max(1, names.length - spare));
  const leavable = names.slice(0, names.length - joiners.length);
  const events = []; // {type, name, slot}

  if (sc.shape === "churn") {
    const maxChurn = Math.max(1, Math.round(sc.maxChurn || 2));
    const stride = Math.max(3, Math.round(horizon / 3));
    let exitAt = sc.exitSlot > 0 ? clampExit(rel(sc.exitSlot)) : clampExit(rel(anchors.exit));
    let joinAt = sc.joinSlot > 0 ? clampJoin(rel(sc.joinSlot)) : clampJoin(rel(anchors.join));
    let exits = 0, joins = 0, slot = Math.min(exitAt, joinAt);
    // Alternate beats, never dropping below min_present.
    while ((exits < maxChurn || joins < maxChurn) && slot <= rel(horizon)) {
      const presentCount = names.length - joiners.length + joins - exits;
      if (exits < maxChurn && presentCount - 1 >= minPresent && leavable.length) {
        const name = leavable[exits % leavable.length];
        if (!events.some((e) => e.name === name && e.type === "exit" && e.slot >= start)) {
          events.push({ type: "exit", name, slot });
          exits++;
        }
      } else if (joins < maxChurn && joiners.length) {
        const name = joiners[joins % joiners.length];
        if (!events.some((e) => e.name === name && e.type === "join" && e.slot >= start)) {
          events.push({ type: "join", name, slot });
          joins++;
        }
      }
      slot += stride;
    }
  } else {
    // minimal: at most one leave and one join. Exactly one joiner (the last
    // cast member); everyone else starts present and the last of them leaves.
    const joiner = names[names.length - 1];
    const leaver = names.length > 1 ? names[names.length - 2] : null;
    let exitAt = sc.exitSlot > 0 ? clampExit(rel(sc.exitSlot)) : clampExit(rel(anchors.exit));
    let joinAt;
    if (spare >= 2 && sc.joinSlot > 0) joinAt = clampJoin(rel(sc.joinSlot));
    else if (spare >= 2) joinAt = clampJoin(rel(anchors.join));
    else joinAt = exitAt + 1; // replacement: the join follows the leave
    if (spare < 2) {
      // The replacement join must follow the exit AND leave a reply to be
      // present in — pull the exit back when both cannot fit the horizon.
      joinAt = exitAt + 1;
      const lastJoin = rel(horizon - 1);
      if (joinAt > lastJoin) { exitAt = Math.max(start, lastJoin - 1); joinAt = exitAt + 1; }
    } else if (joinAt > rel(horizon - 1)) {
      joinAt = rel(horizon - 1);
    }
    if (leaver) events.push({ type: "exit", name: leaver, slot: exitAt });
    if (joiner && joinAt > exitAt) events.push({ type: "join", name: joiner, slot: joinAt });
    else if (joiner && spare >= 2) events.push({ type: "join", name: joiner, slot: joinAt });
  }

  for (const e of events) {
    if (e.type === "join") plan[e.name].enter = e.slot;
    else plan[e.name].exit = e.slot;
  }
  // A joiner scheduled to leave again is not supported (one beat per name).
  return { plan, feasible: events.length > 0, reason: events.length ? "" : "no beat fits the horizon" };
}

// Initialize the runtime cast state on the chat record.
export function initCast(chat, names, sc) {
  const start = assistantReplyCount(chat) + 1;
  const { plan, feasible, reason } = buildPlan(names, sc, start);
  const states = {};
  for (const n of names) states[n] = plan[n].enter > 0 ? "absent" : "present";
  const prev = chat.cast;
  // Auto-tracked characters keep their lifecycle across a schedule reset.
  const autoNames = new Set(Object.entries((prev && prev.plan) || {}).filter(([, p]) => p.auto).map(([n]) => n));
  for (const n of names) if (autoNames.has(n)) plan[n].auto = true;
  chat.cast = {
    plan, states, start, feasible, reason,
    pending: [],          // issued-but-unlanded transitions {name, type, slot}
    deferrals: {},        // name -> count of slipped replies
    events: [],           // {slot, name, event}
    offset: hashStr(chat.id || "chat"),
    guidance: (prev && prev.guidance) || {},  // per-character contextual transition guidance
    scene: (prev && prev.scene) || "",        // rolling scene summary (scene director)
  };
  return chat.cast;
}

export function assistantReplyCount(chat) {
  return (chat.messages || []).filter((m) => m.role === "assistant" && m.kind !== "summary").length;
}

// Keep runtime state consistent with the current cast membership. New
// characters enter as present (no scheduled beat); removed ones are dropped.
export function syncCast(chat, names, sc) {
  if (!sc.enabled) return null;
  if (!chat.cast) return initCast(chat, names, sc);
  const c = chat.cast;
  for (const n of names) {
    if (!(n in c.states)) {
      c.states[n] = "present";
      c.plan[n] = { enter: 0, exit: null };
    }
  }
  for (const n of Object.keys(c.states)) {
    if (!names.includes(n)) {
      delete c.states[n];
      delete c.plan[n];
      delete c.deferrals[n];
      c.pending = c.pending.filter((p) => p.name !== n);
    }
  }
  return c;
}

// Transitions to narrate on `slot`: newly scheduled beats + deferred ones.
// Pure — safe to call from render paths.
export function peekTransitions(chat, slot) {
  const c = chat.cast;
  if (!c) return [];
  const out = [...c.pending];
  for (const [name, p] of Object.entries(c.plan)) {
    if (p.enter === slot && c.states[name] === "absent") out.push({ name, type: "join", slot });
    else if (p.exit === slot && c.states[name] === "present") out.push({ name, type: "exit", slot });
  }
  return out;
}

// Issuing sets the mid-transition state (idempotent within a slot).
export function transitionsForSlot(chat, slot) {
  const c = chat.cast;
  if (!c) return [];
  const out = peekTransitions(chat, slot);
  for (const t of out) {
    if (c.pending.some((p) => p.name === t.name && p.type === t.type)) continue;
    c.states[t.name] = t.type === "join" ? "arriving" : "exiting";
    c.pending.push({ name: t.name, type: t.type, slot: t.slot });
  }
  return out;
}

// ---------------------------------------------------------------- notes

function guidanceLine(list, defaults, slot, offset) {
  const src = (list && list.length ? list : defaults).filter((g) => String(g).trim());
  if (!src.length) return "";
  return String(src[(slot - 1 + offset) % src.length]).trim();
}

// The per-reply cast note. Depends ONLY on the present/absent sets and this
// reply's transitions — never on the slot index — so non-transition replies
// get byte-identical notes (prefix-cache friendly).
export function castNote(chat, names, slot) {
  const c = chat.cast;
  if (!c) return "";
  const sc = { ...defaultSceneCast(), ...(chat.settings.sceneCast || {}) };
  const trans = peekTransitions(chat, slot);
  const arriving = trans.filter((t) => t.type === "join").map((t) => t.name);
  const exiting = trans.filter((t) => t.type === "exit").map((t) => t.name);
  const present = names.filter((n) => ["present", "exiting"].includes(c.states[n]) && !arriving.includes(n));
  const absent = names.filter((n) => ["absent", "exited"].includes(c.states[n]) && !arriving.includes(n));
  const lines = ["SCENE CAST:"];
  lines.push(`PRESENT: ${present.length ? present.join(", ") : "(none)"}.`);
  if (arriving.length) lines.push(`ARRIVING IN THIS REPLY: ${arriving.join(", ")}.`);
  if (absent.length) lines.push(`NOT IN THE SCENE: ${absent.join(", ")}.`);
  lines.push("Do not give the absent characters dialogue, actions, thoughts or feelings. They are not here.");
  for (const t of trans) {
    // Per-character contextual guidance (scene director / auto-track) wins
    // over the generic guidance lists.
    const own = c.guidance && c.guidance[t.name];
    if (t.type === "exit") {
      const g = (own && own.exit) || guidanceLine(sc.exitGuidance, DEFAULT_EXIT_GUIDANCE, slot, c.offset);
      lines.push(
        `${t.name} LEAVES the scene in this reply. Have ${t.name} exit naturally -- give them a concrete reason ` +
        `to go -- somewhere to be, someone waiting, a shift ending -- and let them actually leave the room. ` +
        (g ? `This exit: ${g}. ` : "") +
        `After this reply ${t.name} is gone: do not write ${t.name} again.`
      );
    } else {
      const g = (own && own.arrival) || guidanceLine(sc.arrivalGuidance, DEFAULT_ARRIVAL_GUIDANCE, slot, c.offset);
      lines.push(
        `${t.name} ARRIVES in this reply. Bring ${t.name} into the scene with a natural entrance` +
        (g ? ` -- ${g}` : "") +
        ` -- and let them join the conversation. After this reply ${t.name} is present.`
      );
    }
  }
  if (sc.allowCutaway && trans.length) {
    lines.push(
      "CUT-AWAY: You may open on a brief moment elsewhere in this world, while the user is not present. " +
      "Keep it short, keep it to the characters who are actually there, and rejoin the main thread before the reply ends."
    );
  }
  return lines.join("\n");
}

// Fix directive appended after a continuity violation (same-slot retry).
export function continuityFixNote(violations) {
  const names = [...new Set(violations.map((v) => v.name))];
  return (
    "SCENE CONTINUITY FIX: A character who has left the scene (or has not arrived yet) cannot speak, act, " +
    "be seen or be described as present again. Remove every line, action and reaction belonging to " +
    names.join(", ") + " — they are not in this room. Rewrite the reply without them; other characters may " +
    "mention them only as someone who is gone or not yet here."
  );
}

// ---------------------------------------------------------------- detection

const DEPARTURE_RE = new RegExp(
  "\\b(?:" + [
    "left", "leave", "leaves", "leaving",
    "departed", "depart", "departs", "departing",
    "exited", "exit", "exits", "exiting",
    "walked out", "walks out", "walking out",
    "walked away", "walks away", "walking away",
    "headed for the door", "heads for the door", "heading for the door",
    "headed out", "heads out", "heading out",
    "out the door",
    "said goodbye", "says goodbye", "saying goodbye", "say goodbye",
    "bade farewell", "bid farewell",
    "stormed out", "storms out", "storming out", "stormed off", "storms off",
    "slipped out", "slips out", "slipping out",
    "slipped away", "slips away", "slipping away",
    "rushed out", "rushes out", "rushing out",
    "hurried out", "hurries out", "hurrying out",
    "took off", "takes off", "taking off",
    "have to go", "has to go", "had to go", "having to go",
    "gotta go", "must go", "must be going", "should go", "should be going",
    "on (?:my|his|her|their|our) way",
    "turned to leave", "turns to leave", "turning to leave",
    "made to leave", "makes to leave", "making to leave",
    "started to leave", "starts to leave", "starting to leave",
    "began to leave", "begins to leave", "beginning to leave",
    "stood to leave", "stands to leave", "standing to leave",
    "rose to leave", "rises to leave", "rising to leave",
    "grabbed (?:his|her|their) coat", "grabs (?:his|her|their) coat", "grabbing (?:his|her|their) coat",
  ].join("|") + ")\\b",
  "gi"
);

const ARRIVAL_RE = new RegExp(
  "\\b(?:" + [
    "arrived", "arrive", "arrives", "arriving",
    "entered", "enters", "entering",
    "came in", "comes in", "coming in",
    "walked in", "walks in", "walking in",
    "stepped in", "steps in", "stepping in",
    "appeared", "appears", "appearing",
    "showed up", "shows up", "showing up",
    "burst in", "bursts in", "bursting in",
    "came through the door", "comes through the door", "coming through the door",
    "walked through the door", "walks through the door",
    "let (?:himself|herself|themselves) in", "lets (?:himself|herself|themselves) in", "letting (?:himself|herself|themselves) in",
    "joined (?:them|us|the conversation)", "joins (?:them|us|the conversation)", "joining (?:them|us|the conversation)",
    "pushed the door open", "pushes the door open", "pushing the door open",
    "came to join", "comes to join", "coming to join",
  ].join("|") + ")\\b",
  "gi"
);

// Negated / non-actualized / merely-discussed transitions are never evidence.
const BLOCKED_PREFIX_RE = /\b(?:not|never|without|almost|nearly|barely|refused to|decided against|no intention of|pretended to|thought about|talked about|talking about|talks about|discussed|discussing|mentions|mentioned|mentioning|joked about|dreamed of|dreamt of|imagined|considered|hesitated to|about to|going to|planning to|plans to|planned to|meant to|intends to|intended to|would|could|might|may)\b|n't\b/i;
const PRONOUN_RE = /\b(?:he|she|they|him|her|them|his|hers|their)\b/i;

function sentences(text) {
  return String(text || "").split(/(?<=[.!?…])\s+|\n+/).filter((s) => s.trim());
}

function nameRe(name) {
  const esc = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp("(^|[^\\p{L}\\p{N}])(" + esc + ")($|[^\\p{L}\\p{N}])", "giu");
}

function namePositions(sentence, name) {
  const out = [];
  for (const m of sentence.matchAll(nameRe(name))) {
    out.push({ start: m.index + m[1].length, end: m.index + m[1].length + m[2].length });
  }
  return out;
}

function negatedBefore(sentence, verbStart) {
  const prefix = sentence.slice(0, verbStart).split(/\s+/).slice(-6).join(" ");
  return BLOCKED_PREFIX_RE.test(prefix);
}

// Evidence that `name` performed the transition in `text`. Attribution:
// - narration verb → the candidate name NEAREST before the verb (objects of
//   perception verbs, "Cole watched Ines leave", credit the object);
// - phrase inside dialogue → the speaker the quote is attributed to;
// - pronoun in a name-less sentence → resolved by the preceding narration
//   subject ("Ines grabbed her coat. She headed for the door."), so a narrated
//   transition still lands when SEVERAL beats are pending (soleCandidate false).
//   A singular pronoun resolves to the last named subject; "they" resolves to a
//   plural subject only when this name was one of the named subjects. Without a
//   tracked subject, falls back to the sole mid-transition candidate.
export function findTransitionEvidence(text, name, kind, soleCandidate, allNames) {
  const re = kind === "exit" ? DEPARTURE_RE : ARRIVAL_RE;
  const everyone = allNames && allNames.length ? allNames : [name];
  const esc = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const saidBeforeRe = new RegExp("\\b" + esc + "\\b(?:\\s+\\w+){0,4}\\s+(?:" + SPEECH_VERBS + ")\\b[,:]?\\s*$", "i");
  const saidAfterRe = new RegExp("^[,:]?\\s*(?:" + esc + "\\s+(?:" + SPEECH_VERBS + ")\\b|(?:" + SPEECH_VERBS + ")\\s+" + esc + "\\b)", "i");
  const pronounSaidRe = new RegExp("^[,:]?\\s*(?:he|she|they)\\s+(?:" + SPEECH_VERBS + ")\\b", "i");
  // Discourse subject carried across sentences (narration only, quotes blanked).
  let subj = null, subjPlural = false;
  const resolvesPronoun = (pronoun) => {
    if (soleCandidate) return true;
    if (pronoun === "they") return subjPlural;
    return subj === name;
  };
  for (const sent of sentences(text)) {
    const spans = quoteSpans(sent);
    const anyName = everyone.some((n) => namePositions(sent, n).length > 0);
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(sent))) {
      if (negatedBefore(sent, m.index)) continue;
      const inQuote = spans.find((s) => m.index >= s.start && m.index < s.end);
      if (inQuote) {
        const before = sent.slice(0, inQuote.start);
        const after = sent.slice(inQuote.end);
        if (saidBeforeRe.test(before) || saidAfterRe.test(after)) return true;
        const pm = after.match(/^\s*[,:]?\s*(he|she|they)\s+(?:said|says|asked|asks|replied|replies|whispered|whispers|muttered|mutters|answered|answers|added|adds|called|calls)\b/i);
        if (!anyName && pm && resolvesPronoun(pm[1].toLowerCase())) return true;
        continue;
      }
      // nearest candidate-name occurrence strictly before the verb
      let best = null, bestStart = -1;
      for (const n of everyone) {
        for (const p of namePositions(sent, n)) {
          if (p.end <= m.index && p.start > bestStart) { best = n; bestStart = p.start; }
        }
      }
      if (best) {
        if (best === name) return true;
        continue; // the verb belongs to another character
      }
      if (!anyName && PRONOUN_RE.test(sent)) {
        const pm = sent.match(/\b(he|she|they)\b/i);
        if (pm && resolvesPronoun(pm[1].toLowerCase())) return true;
      }
    }
    // Update the discourse subject from this sentence's narration (a name-less
    // pronoun sentence leaves the previous subject in force).
    const narr = blankQuotes(sent);
    const named = [];
    for (const n of everyone) {
      const ps = namePositions(narr, n);
      if (ps.length) named.push({ n, start: ps[ps.length - 1].start });
    }
    if (named.length) {
      named.sort((a, b) => a.start - b.start);
      subj = named[named.length - 1].n;
      subjPlural = named.length >= 2 && named.some((x) => x.n === name);
    }
  }
  return false;
}

function transitionLanded(text, name, type, sc, soleCandidate, allNames) {
  const mode = ["evidence", "name", "always"].includes(sc.exitDetection) ? sc.exitDetection : "always";
  if (mode === "always") return true;
  if (mode === "name") {
    return sentences(text).some((s) => namePositions(s, name).length > 0);
  }
  return findTransitionEvidence(text, name, type, soleCandidate, allNames);
}

// Advance the state machine after a completed reply. Returns
// {events, violations}. After maxDeferrals, BOTH beat kinds are forced:
// a forgotten exit still removes the character (exits STICK — cancelling
// them bounced characters back into the next reply, user report 2026-12-21;
// the continuity guard catches any later appearance), a forgotten arrival
// forces present. The continuity check never blocks a character whose beat
// THIS reply was asked to narrate (v14.3 invariant).
export function advanceCast(chat, slot, replyText, names) {
  const c = chat.cast;
  const sc = { ...defaultSceneCast(), ...(chat.settings.sceneCast || {}) };
  const events = [];
  if (!c) return { events, violations: [] };
  const trans = transitionsForSlot(chat, slot);
  const transNames = new Set(trans.map((t) => t.name));
  const blocked = names
    .filter((n) => ["absent", "exited"].includes(c.states[n]) && !transNames.has(n))
    .map((n) => ({ name: n, state: c.states[n] }));
  const violations = checkContinuity(replyText, blocked, names);

  const maxDeferrals = Math.max(0, Math.round(sc.maxDeferrals ?? 1));
  for (const t of trans) {
    const sole = trans.filter((x) => x.type === t.type).length === 1;
    const landed = transitionLanded(replyText, t.name, t.type, sc, sole, names);
    const d = c.deferrals[t.name] || 0;
    if (landed) {
      c.states[t.name] = t.type === "exit" ? "exited" : "present";
      c.deferrals[t.name] = 0;
      c.pending = c.pending.filter((p) => !(p.name === t.name && p.type === t.type));
      events.push({ slot, name: t.name, event: t.type === "exit" ? "exited" : "arrived" });
    } else if (d + 1 > maxDeferrals) {
      const forcedExit = t.type === "exit";
      c.states[t.name] = forcedExit ? "exited" : "present";
      c.deferrals[t.name] = 0;
      c.pending = c.pending.filter((p) => !(p.name === t.name && p.type === t.type));
      events.push({ slot, name: t.name, event: forcedExit ? "exit_forced" : "arrival_forced" });
    } else {
      c.deferrals[t.name] = d + 1;
      events.push({ slot, name: t.name, event: t.type === "exit" ? "exit_deferred" : "arrival_deferred" });
    }
  }
  c.events.push(...events);
  if (c.events.length > 200) c.events = c.events.slice(-200);
  return { events, violations };
}

// ---------------------------------------------------------------- continuity

const SPEECH_VERBS = "said|says|asked|asks|replied|replies|whispered|whispers|shouted|shouts|muttered|mutters|answered|answers|called|calls|added|adds|murmured|murmurs|snapped|snaps|growled|growls|spoke|speaks|told|tells|remarked|remarks|observed|observes|stated|states|announced|announces|declared|declares|continued|continues|began|begins|started|starts";

const ACTION_VERBS = new RegExp(
  "\\b(?:" + [
    "nodded", "nods", "walked", "walks", "smiled", "smiles", "sighed", "sighs",
    "laughed", "laughs", "grabbed", "grabs", "turned", "turns", "looked", "looks",
    "reached", "reaches", "stepped", "steps", "stood", "stands", "sat", "sits",
    "leaned", "leans", "shook", "shakes", "shrugged", "shrugs", "frowned", "frowns",
    "glanced", "glances", "stared", "stares", "waved", "waves", "picked", "picks",
    "pulled", "pulls", "pushed", "pushes", "opened", "opens", "closed", "closes",
    "took", "takes", "gave", "gives", "handed", "hands", "moved", "moves",
    "crossed", "crosses", "rose", "rises", "raised", "raises", "tilted", "tilts",
    "blinked", "blinks", "swallowed", "swallows", "exhaled", "exhales", "inhaled", "inhales",
    "gestured", "gestures", "pointed", "points", "touched", "touches", "held", "holds",
    "set", "sets", "put", "puts", "placed", "places", "dropped", "drops",
    "lifted", "lifts", "carried", "carries", "poured", "pours", "sipped", "sips",
    "drank", "drinks", "ate", "eats", "wiped", "wipes", "brushed", "brushes",
    "adjusted", "adjusts", "straightened", "straightens", "folded", "folds", "tapped", "taps",
    "rubbed", "rubs", "scratched", "scratches", "ran", "runs", "hurried", "hurries",
    "rushed", "rushes", "paced", "paces", "halted", "halts", "stopped", "stops",
    "paused", "pauses", "waited", "waits", "watched", "watches", "listened", "listens",
    "heard", "hears", "saw", "sees", "noticed", "notices", "peered", "peers",
    "squinted", "squints", "winced", "winces", "flinched", "flinches", "trembled", "trembles",
    "shivered", "shivers", "stiffened", "stiffens", "relaxed", "relaxes", "slumped", "slumps",
    "bent", "bends", "knelt", "kneels", "crouched", "crouches", "jumped", "jumps",
    "climbed", "climbs", "approached", "approaches", "retreated", "retreats", "backed", "backs",
    "followed", "follows", "led", "leads", "greeted", "greets", "welcomed", "welcomes",
    "hugged", "hugs", "embraced", "embraces", "kissed", "kisses", "patted", "pats",
    "squeezed", "squeezes", "gripped", "grips", "clasped", "clasps", "spoke", "speaks",
    "entered", "enters", "arrived", "arrives", "left", "leaves", "departed", "departs",
    "appeared", "appears", "returned", "returns", "came", "comes", "went", "goes",
    // bare infinitives (perception-verb objects: "watched Melody leave")
    "leave", "go", "come", "walk", "run", "enter", "exit", "arrive", "depart",
    "appear", "return", "stand", "sit", "smile", "nod", "laugh", "look", "turn",
    "step", "reach", "grab", "pull", "push", "open", "close", "take", "give",
    "move", "rise", "speak", "say", "watch", "wait", "stop", "pause", "follow",
    "lead", "touch", "hold", "point", "gesture", "tremble", "flinch", "wince",
    "sigh", "shrug", "frown", "glance", "stare", "wave",
  ].join("|") + ")\\b",
  "gi"
);

const PREPOSITIONS = new Set([
  "at", "to", "with", "beside", "towards", "toward", "near", "behind", "across",
  "from", "of", "about", "for", "on", "over", "under", "past", "around",
  "against", "onto", "into", "upon", "within", "without", "alongside",
  "opposite", "beneath", "besides", "between", "among", "through", "by",
]);

function blankQuotes(text) {
  // Replace quoted dialogue with spaces (keep newlines) so a character being
  // DISCUSSED is never mistaken for a character being PRESENT.
  return String(text || "")
    .replace(/"[^"\n]*"|“[^”\n]*”/g, (m) => m.replace(/[^\n]/g, " "));
}

function quoteSpans(text) {
  const out = [];
  const re = /["“]([^"“”\n]*)["”]/g;
  let m;
  while ((m = re.exec(text))) out.push({ start: m.index, end: m.index + m[0].length });
  return out;
}

// Mechanical (no LLM) check: blocked characters may not speak or act.
// Catches attributed dialogue (chat's **Name** [emotion]: format, script
// prefixes, speech-verb attribution) and narration actions. Deliberately
// ignores mentions, preposition objects and possessives.
export function checkContinuity(text, blocked, allNames) {
  const out = [];
  if (!blocked || !blocked.length || !text) return out;
  const lower = new Map(blocked.map((b) => [b.name.toLowerCase(), b]));
  const nameList = allNames || blocked.map((b) => b.name);
  const push = (name, kind, excerpt) => {
    const b = lower.get(name.toLowerCase());
    if (!b) return;
    const k = (b.state === "exited" ? "exited" : "absent") + "_" + kind;
    if (!out.some((v) => v.name === b.name && v.kind === k)) {
      out.push({ name: b.name, kind: k, excerpt: String(excerpt).trim().slice(0, 140) });
    }
  };

  // 1) Chat speaker tags: **Name** [emotion]: "..." / **Name**: "..."
  const tagRe = /\*\*([^*\n]{1,40})\*\*\s*(?:\[[^\]\n]{1,24}\])?\s*(:|["“])/g;
  let m;
  while ((m = tagRe.exec(text))) {
    if (lower.has(m[1].trim().toLowerCase())) push(m[1].trim(), "speaks", m[0]);
  }

  // 2) Script-style bare prefix: Name: "..."
  for (const b of blocked) {
    const re = new RegExp("(?:^|\\n)\\s*" + b.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\s*:\\s*[\"“]", "gi");
    if (re.test(text)) push(b.name, "speaks", b.name + ": …");
  }

  // 3) Speech-verb attribution around quoted spans (narration only).
  const spans = quoteSpans(text);
  for (const b of blocked) {
    const esc = b.name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const beforeRe = new RegExp("\\b" + esc + "\\b(?:\\s+\\w+){0,4}\\s+(?:" + SPEECH_VERBS + ")\\b[,:]?\\s*$", "i");
    const afterRe = new RegExp("^[,:]?\\s*(?:" + esc + "\\s+(?:" + SPEECH_VERBS + ")\\b|(?:" + SPEECH_VERBS + ")\\s+" + esc + "\\b)", "i");
    const genericAfterRe = new RegExp("^[,:]?\\s*(?:\\w+\\s+(?:" + SPEECH_VERBS + ")\\b|(?:" + SPEECH_VERBS + ")\\s+\\w+)", "i");
    for (const s of spans) {
      const before = text.slice(Math.max(0, s.start - 80), s.start);
      const after = text.slice(s.end, s.end + 80);
      if (beforeRe.test(before) || afterRe.test(after)) {
        push(b.name, "speaks", text.slice(Math.max(0, s.start - 40), Math.min(text.length, s.end + 40)));
        break;
      }
      // A quote right after a sentence whose actor is the blocked name is
      // theirs ("Cole leaned in the doorway. \"Still here, then.\"") — but
      // never when the quote is explicitly attributed to someone else.
      if (genericAfterRe.test(after)) continue;
      const beforeSents = sentences(before);
      const lastSent = beforeSents[beforeSents.length - 1] || "";
      if (!namePositions(lastSent, b.name).length) continue;
      if (nameList.some((n) => n.toLowerCase() !== b.name.toLowerCase() && namePositions(lastSent, n).length)) continue;
      ACTION_VERBS.lastIndex = 0;
      if (ACTION_VERBS.test(lastSent)) {
        push(b.name, "speaks", text.slice(Math.max(0, s.start - 40), Math.min(text.length, s.end + 40)));
        break;
      }
    }
  }

  // 4) Narration actions: blocked name + action verb in the same sentence,
  //    quotes blanked, possessives and preposition objects excluded.
  const narration = blankQuotes(text);
  for (const sent of sentences(narration)) {
    for (const b of blocked) {
      const positions = namePositions(sent, b.name);
      for (const p of positions) {
        const after = sent.slice(p.end);
        if (/^\s*['’]s?\b/.test(after)) continue; // possessive
        const beforeWords = sent.slice(0, p.start).trim().split(/\s+/);
        const prev = (beforeWords[beforeWords.length - 1] || "").toLowerCase().replace(/[^a-z]/g, "");
        const prev2 = (beforeWords[beforeWords.length - 2] || "").toLowerCase().replace(/[^a-z]/g, "");
        if (PREPOSITIONS.has(prev) || (PREPOSITIONS.has(prev2) && ["the", "a", "an"].includes(prev))) continue;
        ACTION_VERBS.lastIndex = 0;
        let v;
        while ((v = ACTION_VERBS.exec(after))) {
          const between = after.slice(0, v.index);
          const otherName = nameList.some((n) => n.toLowerCase() !== b.name.toLowerCase() && namePositions(between, n).length > 0);
          if (otherName) break; // the verb belongs to a later-named actor
          push(b.name, "acts", sent);
          break;
        }
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- auto-track

// Words that are never character names when capitalized at a sentence start
// (pronouns, articles, conjunctions, time words, roles, emotion tags).
const NAME_STOPWORDS = new Set((
  "i we you he she they it me him her them us my our your his hers their its mine ours yours theirs " +
  "the a an and but or so then now suddenly outside inside meanwhile later before after soon finally here there this that these those " +
  "what when where who why how if because although though while as at in on by for from with without within through across behind beside between beyond near over under up down off out around above below against along amid among upon toward towards into onto past since until unless whether nor yet " +
  "both each every some any no not never always often sometimes usually perhaps maybe surely indeed however therefore thus hence also besides instead otherwise rather almost nearly barely hardly even only just still already once twice again together alone away back forward ahead " +
  "everywhere nowhere somewhere anywhere everyone someone nobody everybody somebody anyone everything something nothing anything all another other others such same different new old young little big small large great good bad first last next previous second third " +
  "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december " +
  "narrator narration system user persona character characters npc gm dm assistant model ai note warning summary scene action thought thoughts ooc " +
  "neutral happy amused sad angry annoyed surprised fearful disgusted thinking confused embarrassed smug affectionate determined hopeful bored mischievous " +
  "one two three four five six seven eight nine ten"
).split(/\s+/));

const NAME_PARTICLES = new Set(["van", "von", "de", "der", "den", "la", "del", "della", "di", "da", "al", "bin", "ibn", "dos", "das", "do", "ter", "ten"]);

// Strong person-entering verbs for introduction detection. "appeared" is
// deliberately excluded: abstract subjects ("Hope appeared on her face")
// would false-positive as new characters.
const INTRO_ARRIVAL_RE = new RegExp(
  "\\b(?:" + [
    "arrived", "arrive", "arrives", "arriving",
    "entered", "enters", "entering",
    "came in", "comes in", "coming in",
    "walked in", "walks in", "walking in",
    "stepped in", "steps in", "stepping in",
    "showed up", "shows up", "showing up",
    "burst in", "bursts in", "bursting in",
    "came through the door", "comes through the door", "coming through the door",
    "walked through the door", "walks through the door",
    "let (?:himself|herself|themselves) in", "lets (?:himself|herself|themselves) in", "letting (?:himself|herself|themselves) in",
    "joined (?:them|us|the conversation)", "joins (?:them|us|the conversation)", "joining (?:them|us|the conversation)",
    "pushed the door open", "pushes the door open", "pushing the door open",
    "came to join", "comes to join", "coming to join",
  ].join("|") + ")\\b",
  "gi"
);

// Capitalized proper-name runs in a sentence (up to 4 words, allowing lowercase
// nobiliary particles: "Ines", "Captain Reynolds", "van der Berg"). Leading /
// trailing stopwords are trimmed, so "The door" yields nothing.
function properNameRuns(sentence) {
  const tokens = [];
  const re = /[\p{L}'’-]+/gu;
  let m;
  while ((m = re.exec(sentence))) tokens.push({ w: m[0], start: m.index, end: m.index + m[0].length });
  const isCap = (w) => /^\p{Lu}/u.test(w);
  const out = [];
  for (let i = 0; i < tokens.length; i++) {
    if (!isCap(tokens[i].w)) continue;
    const run = [tokens[i]];
    let j = i;
    while (j + 1 < tokens.length) {
      const nxt = tokens[j + 1];
      if (sentence.slice(tokens[j].end, nxt.start) !== " ") break;
      if (isCap(nxt.w) || NAME_PARTICLES.has(nxt.w.toLowerCase())) { run.push(nxt); j++; continue; }
      break;
    }
    // A name must end on a capitalized word (drop trailing particles), and
    // leading/trailing stopwords are never part of a name.
    while (run.length && !isCap(run[run.length - 1].w)) run.pop();
    while (run.length && NAME_STOPWORDS.has(run[0].w.toLowerCase())) run.shift();
    while (run.length && NAME_STOPWORDS.has(run[run.length - 1].w.toLowerCase())) run.pop();
    if (run.length && run.length <= 4) {
      out.push({ name: run.map((t) => t.w).join(" "), start: run[0].start, end: run[run.length - 1].end });
    }
    i = j;
  }
  return out;
}

// Detect characters the narrator introduced in a reply who are not yet in the
// cast. Two signals, both mechanical (no LLM, any endpoint):
//   1. Speaker tags — the narrator-mode format (**Name** [emotion]: "..." or
//      Name: "..."): a character who speaks is present.
//   2. Silent entrances — an unknown proper name attributed as the actor of a
//      strong entering verb in narration (quotes blanked: a character merely
//      DISCUSSED is not introduced; negated verbs never count).
// Returns [{name, excerpt}] (max 3), excerpt = the reply's sentences about them.
export function detectNewCharacters(text, knownNames, opts = {}) {
  const known = (knownNames || []).map((n) => n.toLowerCase());
  const persona = (opts.personaName || "").toLowerCase();
  const dismissed = new Set((opts.dismissed || []).map((n) => n.toLowerCase()));
  const okName = (n) => {
    const l = n.toLowerCase();
    return n.length >= 2 && n.length <= 40 && /\p{L}/u.test(n) &&
      !known.includes(l) && l !== persona && !dismissed.has(l) && !NAME_STOPWORDS.has(l);
  };
  const found = new Map();
  const add = (name) => {
    const l = name.toLowerCase();
    if (!okName(name) || found.has(l)) return;
    found.set(l, { name, excerpt: "" });
  };

  const tagRe = /\*\*([^*\n]{1,40})\*\*\s*(?:\[[^\]\n]{1,24}\])?\s*(:|["“])/g;
  let m;
  while ((m = tagRe.exec(text))) add(m[1].trim());
  const scriptRe = /(?:^|\n)\s*(\p{Lu}[\p{L}'’ -]{0,39})\s*:\s*["“]/gu;
  while ((m = scriptRe.exec(text))) {
    const cand = m[1].trim();
    const runs = properNameRuns(cand);
    if (runs.length === 1 && runs[0].name === cand) add(cand);
  }

  const narration = blankQuotes(text);
  for (const sent of sentences(narration)) {
    const runs = properNameRuns(sent).filter((r) => okName(r.name));
    if (!runs.length) continue;
    INTRO_ARRIVAL_RE.lastIndex = 0;
    let v;
    while ((v = INTRO_ARRIVAL_RE.exec(sent))) {
      if (negatedBefore(sent, v.index)) continue;
      // nearest name-like actor strictly before the verb (known names win ties
      // by position — an entrance credited to a tracked character is not new)
      let best = null, bestStart = -1;
      for (const n of knownNames || []) {
        for (const p of namePositions(sent, n)) {
          if (p.end <= v.index && p.start > bestStart) { best = n; bestStart = p.start; }
        }
      }
      for (const r of runs) {
        if (r.end <= v.index && r.start > bestStart) { best = r.name; bestStart = r.start; }
      }
      if (best && !known.includes(best.toLowerCase())) add(best);
    }
  }

  const out = [...found.values()].slice(0, 3);
  for (const f of out) {
    const sents = sentences(text).filter((s) => namePositions(s, f.name).length).slice(0, 3);
    f.excerpt = sents.join(" ").replace(/\s+/g, " ").trim().slice(0, 700);
  }
  return out;
}

// Flag a cast member as auto-tracked (subject to the ongoing enter/exit lifecycle).
export function markAuto(chat, name) {
  const c = chat.cast;
  if (c && c.plan[name]) c.plan[name].auto = true;
}

// Arm one transition beat for `name` at absolute `slot` with optional
// contextual guidance. Returns false when the state does not allow the beat.
export function scheduleBeat(chat, name, type, slot, guidance) {
  const c = chat.cast;
  if (!c || !c.plan[name]) return false;
  if (type === "exit") {
    if (c.states[name] !== "present") return false;
    c.plan[name].exit = slot;
  } else {
    if (!["absent", "exited"].includes(c.states[name])) return false;
    c.plan[name].enter = slot;
  }
  if (guidance) {
    (c.guidance ||= {})[name] = { ...(c.guidance[name] || {}), [type === "exit" ? "exit" : "arrival"]: String(guidance).slice(0, 300) };
  }
  return true;
}

// Ongoing enter/exit lifecycle for auto-tracked characters when the scene
// director is OFF: a present auto character gets a graceful exit beat (never
// below min_present), an exited one gets a return beat; landed/cancelled beats
// are re-armed. With the director ON it drives the dynamics instead.
export function autoSchedule(chat, sc, nextSlot) {
  const c = chat.cast;
  if (!c || !sc.enabled || !sc.autoTrack || sc.sceneShift || sc.shape === "none") return;
  const horizon = Math.max(4, Math.min(200, Math.round(sc.horizon || 8)));
  const minPresent = Math.max(1, Math.round(sc.minPresent || 2));
  const exitDelay = Math.max(2, Math.round(horizon / 2));
  const returnDelay = Math.max(2, Math.round(horizon / 3));
  const inScene = Object.values(c.states).filter((s) => ["present", "exiting", "arriving"].includes(s)).length;
  let spare = inScene - minPresent;
  for (const [name, p] of Object.entries(c.plan)) {
    if (!p.auto) continue;
    const st = c.states[name];
    if (st === "present") {
      if (p.exit !== null && p.exit < nextSlot) p.exit = null; // landed or cancelled beat
      if (p.exit === null && spare > 0) { p.exit = nextSlot + exitDelay - 1; spare--; }
    } else if (st === "exited" || st === "absent") {
      if (p.enter === 0 || p.enter < nextSlot) p.enter = nextSlot + returnDelay - 1;
    }
  }
}

// ---------------------------------------------------------------- schedule text

export function scheduleText(chat) {
  const c = chat.cast;
  if (!c) return "";
  return Object.entries(c.plan)
    .map(([n, p]) => `${n}:enter ${p.enter} exit ${p.exit === null ? "-" : p.exit}`)
    .join("; ");
}

export function eventsText(chat) {
  const c = chat.cast;
  if (!c || !c.events.length) return "";
  return c.events.map((e) => `${e.name} ${e.event}`).join("; ");
}
