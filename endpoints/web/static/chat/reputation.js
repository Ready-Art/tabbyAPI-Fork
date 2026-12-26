// Roleplay Chat — REPUTATION system (pure engine, Node-testable).
// An optional tracker for how the world sees the player: fame, infamy, and
// standing with each faction/group. A standalone layer on the whole chat —
// composes with RPG (NPC dispositions are personal; reputation is faction-level),
// Isekai, CYOA, gacha, patron, dice and the Scenario Builder's world factions
// (one-click seed). Changes ride the EXISTING post-reply bookkeeping pass (a
// conditional ledger, like Gamer skills) — and the pass runs for reputation
// even when RPG mode is off.
//
// Cache contract (CYOA/gacha/isekai/gamer pattern): the rules block is STABLE
// prefix text; the tracks/scores are mutable and ride the ephemeral depth-0
// reputationNote — new factions and score changes never re-prefill the chat.

export const SCORE_MIN = -100;
export const SCORE_MAX = 100;
export const MAX_TRACKS = 30;

// Faction standing ladder (WoW-style, generic). `min` is the inclusive floor.
export const FACTION_TIERS = [
  { min: -100, label: "Hated" },
  { min: -59, label: "Hostile" },
  { min: -29, label: "Wary" },
  { min: -9, label: "Neutral" },
  { min: 10, label: "Friendly" },
  { min: 30, label: "Honored" },
  { min: 60, label: "Revered" },
  { min: 90, label: "Exalted" },
];

export const FAME_TIERS = [
  { min: 0, label: "Unknown" },
  { min: 10, label: "Known" },
  { min: 30, label: "Renowned" },
  { min: 60, label: "Famous" },
  { min: 90, label: "Legendary" },
];

export const INFAMY_TIERS = [
  { min: 0, label: "Nobody" },
  { min: 10, label: "Suspect" },
  { min: 30, label: "Notorious" },
  { min: 60, label: "Feared" },
  { min: 90, label: "Legendary" },
];

export function clampScore(v) {
  const n = Math.round(Number(v));
  return Number.isFinite(n) ? Math.max(SCORE_MIN, Math.min(SCORE_MAX, n)) : 0;
}

// The tier label for a score on a track kind ("faction" | "fame" | "infamy").
export function repTier(score, kind = "faction") {
  const ladder = kind === "fame" ? FAME_TIERS : kind === "infamy" ? INFAMY_TIERS : FACTION_TIERS;
  const s = clampScore(score);
  let label = ladder[0].label;
  for (const t of ladder) if (s >= t.min) label = t.label;
  return label;
}

export function defaultReputation(uid) {
  return {
    enabled: true,
    tracks: [
      { id: uid(), name: "Fame", kind: "fame", score: 0, note: "Public renown — heroics, deeds witnessed or reported." },
      { id: uid(), name: "Infamy", kind: "infamy", score: 0, note: "Notoriety — crimes, cruelty, betrayals witnessed or reported." },
    ],
    log: [],
  };
}

// Seed faction tracks from the Scenario Builder's world factions (the
// integration path). Existing tracks are never touched. Returns the count added.
export function seedFromFactions(rep, world, uid) {
  if (!rep || !world || !Array.isArray(world.factions)) return 0;
  const have = new Set(rep.tracks.map((t) => t.name.toLowerCase()));
  let added = 0;
  for (const f of world.factions) {
    const name = String(f && f.name || "").trim();
    if (!name || have.has(name.toLowerCase()) || rep.tracks.length >= MAX_TRACKS) continue;
    rep.tracks.push({ id: uid(), name, kind: "faction", score: 0, note: String(f.goal || "").slice(0, 300) });
    have.add(name.toLowerCase());
    added++;
  }
  return added;
}

// Apply parsed reputation updates (from the bookkeeping pass's optional
// reputation array). Upsert by name; "set" wins over "delta"; scores clamp to
// [-100, 100]. New tracks are created for factions the story establishes.
// Pure game logic — returns { changed, entries }.
export function applyReputationUpdate(rep, ups, uid) {
  const entries = [];
  let changed = false;
  const now = Date.now();
  for (const u of ups || []) {
    const name = String(u && u.name || "").trim();
    if (!name) continue;
    let tr = rep.tracks.find((t) => t.name.toLowerCase() === name.toLowerCase());
    if (!tr) {
      const delta = Math.round(Number(u.delta) || 0);
      if (!u.isNew && !delta && u.set === undefined) continue;
      if (rep.tracks.length >= MAX_TRACKS) continue;
      const kind = u.kind === "fame" || u.kind === "infamy" ? u.kind : "faction";
      tr = { id: uid(), name, kind, score: 0, note: "" };
      rep.tracks.push(tr);
      entries.push({ ts: now, text: `Reputation track: ${name} (${kind})` });
      changed = true;
    }
    if (u.note) tr.note = String(u.note).slice(0, 300);
    const before = tr.score;
    if (u.set !== null && u.set !== undefined) tr.score = clampScore(u.set);
    else tr.score = clampScore(tr.score + (Math.round(Number(u.delta) || 0)));
    if (tr.score === before) continue;
    changed = true;
    const d = tr.score - before;
    entries.push({ ts: now, text: `${tr.name} ${d > 0 ? "+" : ""}${d} → ${tr.score} (${repTier(tr.score, tr.kind)})${u.reason ? " — " + u.reason : ""}` });
  }
  if (entries.length) {
    rep.log.unshift(...entries);
    if (rep.log.length > 60) rep.log.length = 60;
  }
  return { changed, entries };
}

// ---------------------------------------------------------------- prompt blocks

// STABLE system-prefix block: the rules + tier semantics. The tracks/scores
// are deliberately ABSENT — they ride reputationStateNote, so standings and
// new factions never re-prefill the chat.
export function reputationSystemBlock(chat, persona, m = (t) => t) {
  const rep = chat && chat.reputation;
  if (!rep || !rep.enabled) return "";
  const name = persona && persona.name ? persona.name : "the player";
  const lines = [];
  lines.push(
    `The world tracks ${name}'s standing: Fame (public renown), Infamy (notoriety), and reputation ` +
    `with each faction or group. The ENGINE maintains the scores — current standings ride the ` +
    `game-state note. Narrate their consequences; never print scores or tiers as meta commentary ` +
    `unless the player asks for their reputation.`
  );
  lines.push(
    `Standing shapes behavior: hostile factions refuse, overcharge, hunt or attack; friendly ones ` +
    `offer discounts, introductions, quests and aid. Personal NPC dispositions (tracked separately) ` +
    `may differ from their faction's standing — a friendly guard in a hostile city is a story.`
  );
  lines.push(
    `Faction ladder: Hated (≤-60) / Hostile (-59..-30) / Wary (-29..-10) / Neutral (-9..9) / ` +
    `Friendly (10..29) / Honored (30..59) / Revered (60..89) / Exalted (≥90). Fame: Unknown → Known → ` +
    `Renowned → Famous → Legendary. Infamy: Nobody → Suspect → Notorious → Feared → Legendary.`
  );
  lines.push(
    `Reputation moves through actions witnessed or reported: deeds spread as rumor, secrets can ` +
    `surface later, and a single public act can shift a faction. Report changes only when the scene ` +
    `justifies them; the engine bookkeeps the deltas. New factions the story establishes gain tracks.`
  );
  lines.push(
    `Never act for ${name}. Reputation is a consequence layer, not a plot device that resolves ` +
    `scenes — it opens and closes doors the player must still walk through.`
  );
  return lines.join("\n");
}

// EPHEMERAL depth-0 state note: the current standings. Never persisted, never
// in the system prefix.
export function reputationStateNote(chat) {
  const rep = chat && chat.reputation;
  if (!rep || !rep.enabled || !rep.tracks || !rep.tracks.length) return "";
  const parts = rep.tracks.map((t) => `${t.name} ${t.score > 0 ? "+" : ""}${t.score} (${repTier(t.score, t.kind)})`);
  return `[Reputation — ${parts.join("; ")}. NPCs and factions act by these standings; never print scores as meta unless the player asks.]`;
}
