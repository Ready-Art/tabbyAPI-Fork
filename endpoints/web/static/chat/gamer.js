// Roleplay Chat — GAMER/System mode (pure engine, Node-testable).
// The "Gamer" fanfic system: reality runs on game rules for the player alone.
// A private System interface — status screen, levels, XP, stats, skills,
// quests, notifications — overlays the story. Composes with the RPG sheet
// (the existing engine pass bookkeeps HP/MP/stats/XP/quests/inventory; this
// module owns the level curve, skill proficiency and the System's voice), and
// stacks with Isekai/CYOA/gacha/patron/dice — all optional layers on one chat.
//
// Cache contract (CYOA/gacha/isekai pattern): the System CONFIG block is stable
// prefix text (editing name/tone is an explicit re-prefill). Mutable state —
// level, XP, skills, the pending level-up announcement — rides the ephemeral
// depth-0 gamerNote, never the system prefix.

export const SYSTEM_TONES = ["neutral", "snarky", "cold", "cheerful", "ominous"];

export const TONE_VOICE = {
  neutral: "clipped and informational — a game interface, no personality",
  snarky: "dry wit — amused by the player's struggles, a quip with every alert",
  cold: "clinical and terse — minimal words, no warmth",
  cheerful: "bright and encouraging — celebrates every gain, gamifies everything",
  ominous: "cryptic and foreboding — alerts read like warnings, rewards like bargains",
};

export const POINTS_PER_LEVEL = 3;
export const XP_PER_LEVEL = 100; // XP to go from level L to L+1 = 100 * L
export const MAX_LEVEL = 999;
export const MAX_SKILLS = 40;

// Cumulative XP required to REACH level L (level 1 → 0).
export function xpTotalFor(level) {
  return XP_PER_LEVEL * (level - 1) * level / 2;
}

// Derive level from total XP (the engine owns Level; the model reports XP).
export function levelFromXp(xp) {
  const x = Math.max(0, Math.floor(Number(xp) || 0));
  let level = 1;
  while (level < MAX_LEVEL && xpTotalFor(level + 1) <= x) level++;
  return { level, into: x - xpTotalFor(level), need: XP_PER_LEVEL * level };
}

export function skillProfMax(level) {
  return 100 * Math.max(1, Math.floor(Number(level) || 1));
}

export function defaultGamer() {
  return {
    enabled: true,
    systemName: "The System",
    tone: "neutral",
    privateHud: true,
    skills: [],
    level: 1,
    pendingAnnounce: null, // {from, to, points} — consumed by the next reply
    log: [],
  };
}

// The Gamer-flavored RPG sheet armed when RPG mode is off. HP/MP pools, the
// six classic stats, XP and unspent Stat Points as counters. The existing RPG
// engine pass bookkeeps all of it unchanged.
export function defaultGamerRpg(uid) {
  const counter = (name, cur, meaning) => ({ id: uid(), name, kind: "counter", cur, max: 0, meaning });
  return {
    enabled: true,
    stats: [
      { id: uid(), name: "HP", kind: "pool", cur: 100, max: 100,
        meaning: "Hit points. Above 75%: fresh. 40-75%: bruised, bleeding, slowed. 15-40%: badly hurt — desperate. Below 15%: critical — the System warns. 0: downed, dying; death only if the story earns it." },
      { id: uid(), name: "MP", kind: "pool", cur: 50, max: 50,
        meaning: "Mana/energy for skills and spells. Minor ~5, standard 10-20, major 30+. Below 20%: casting strains. 0: no casting until it recovers." },
      counter("STR", 10, "Strength — melee damage, lifts, breaking things. 10 = average adult; each point above scales visibly."),
      counter("DEX", 10, "Dexterity — speed, reflexes, precision, evasion."),
      counter("INT", 10, "Intelligence — learning speed, magic power, analysis."),
      counter("VIT", 10, "Vitality — stamina, toughness, HP recovery."),
      counter("WIS", 10, "Wisdom — perception, intuition, mana control."),
      counter("LUK", 10, "Luck — crits, drops, narrow escapes. The System may roll it."),
      counter("XP", 0, "Experience. The ENGINE derives Level from XP (100 × current level to the next) — report XP gains only; never set Level."),
      counter("Stat Points", 0, "Unspent points from level-ups (+3 per level). The player allocates them by telling the System (e.g. 'put 2 into STR'); each allocation raises the stat and spends the points."),
    ],
    quests: [], inventory: [], npcs: [], log: [],
  };
}

// Merge the Gamer stats into an EXISTING sheet (e.g. Isekai's Health-only
// sheet) without touching what's already there — the integration path when
// RPG/Isekai armed a sheet first. Health/mana-equivalent pools satisfy HP/MP
// (no double health bars). Returns the number of stats added.
export function mergeGamerStats(rpg, uid) {
  if (!rpg || !Array.isArray(rpg.stats)) return 0;
  const have = new Set(rpg.stats.map((s) => String(s.name).toLowerCase()));
  const hasHealth = rpg.stats.some((s) => /^(health|hp|hit points|life)$/i.test(s.name));
  const hasMana = rpg.stats.some((s) => /^(mana|mp|magic|energy)$/i.test(s.name));
  let added = 0;
  for (const s of defaultGamerRpg(uid).stats) {
    if (have.has(s.name.toLowerCase())) continue;
    if (s.name === "HP" && hasHealth) continue;
    if (s.name === "MP" && hasMana) continue;
    rpg.stats.push(s);
    added++;
  }
  return added;
}

// Apply parsed skill updates (from the RPG bookkeeping pass's optional skills
// array). Proficiency carries into level-ups; degradation floors at Lv.1/0.
// Pure game logic — returns { changed, entries, levelUps }.
export function applySkillUpdates(gamer, ups, uid) {
  const entries = [];
  const levelUps = [];
  let changed = false;
  const now = Date.now();
  for (const u of ups || []) {
    const name = String(u && u.name || "").trim();
    if (!name) continue;
    let sk = gamer.skills.find((s) => s.name.toLowerCase() === name.toLowerCase());
    if (!sk) {
      if (!u.isNew && !(u.prof > 0)) continue;
      if (gamer.skills.length >= MAX_SKILLS) continue;
      sk = { id: uid(), name, level: 1, prof: 0, profMax: skillProfMax(1), note: "" };
      gamer.skills.push(sk);
      entries.push({ ts: now, text: `Skill acquired: ${sk.name} Lv.1` });
      changed = true;
    }
    if (u.note) sk.note = String(u.note).slice(0, 300);
    const prof = Math.round(Number(u.prof) || 0);
    if (!prof) continue;
    sk.prof += prof;
    while (sk.prof >= sk.profMax) {
      sk.prof -= sk.profMax;
      sk.level++;
      sk.profMax = skillProfMax(sk.level);
      levelUps.push(sk.name);
      entries.push({ ts: now, text: `Skill level up: ${sk.name} Lv.${sk.level}` });
    }
    while (sk.prof < 0 && sk.level > 1) {
      sk.level--;
      sk.profMax = skillProfMax(sk.level);
      sk.prof += sk.profMax;
    }
    if (sk.prof < 0) sk.prof = 0;
    changed = true;
  }
  return { changed, entries, levelUps };
}

// The client-side level engine: after the RPG pass moves XP, derive the level
// and grant stat points on a level-up. Sets gamer.pendingAnnounce (the next
// reply presents the System notification) and logs it. Returns the
// announcement or null. `rpg` is the chat's sheet (Stat Points counter lives
// there so allocations flow through the same bookkeeping pass).
export function applyXpLevel(gamer, rpg) {
  const stats = (rpg && rpg.stats) || [];
  const xpStat = stats.find((s) => /^xp$/i.test(s.name));
  if (!xpStat) return null;
  const { level } = levelFromXp(xpStat.cur);
  const from = Math.max(1, Math.floor(gamer.level || 1));
  gamer.level = level;
  if (level <= from) return null;
  const points = POINTS_PER_LEVEL * (level - from);
  const sp = stats.find((s) => /^stat points?$/i.test(s.name));
  if (sp) sp.cur = (sp.cur || 0) + points;
  gamer.pendingAnnounce = { from, to: level, points };
  gamer.log.unshift({ ts: Date.now(), text: `LEVEL UP ${from} → ${level} (+${points} stat points)` });
  if (gamer.log.length > 60) gamer.log.length = 60;
  return gamer.pendingAnnounce;
}

// ---------------------------------------------------------------- prompt blocks

// STABLE system-prefix block: the System's config + the game rules. Mutable
// state (level/XP/skills/announcement) is deliberately ABSENT — it rides
// gamerStateNote so progression never re-prefills the chat.
export function gamerSystemBlock(chat, persona, m = (t) => t) {
  const g = chat && chat.gamer;
  if (!g || !g.enabled) return "";
  const name = persona && persona.name ? persona.name : "the player";
  const sys = g.systemName || "The System";
  const lines = [];
  lines.push(
    `Genre layer: the Gamer System. Reality runs on game rules for ${name} alone: ${sys} — a private ` +
    `interface only ${name} can see and hear — overlays the world with a status screen, levels, XP, ` +
    `stats, skills, quests and inventory.`
  );
  lines.push(`${sys}'s voice: ${(TONE_VOICE[g.tone] || TONE_VOICE.neutral)}.`);
  if (g.privateHud) {
    lines.push(
      `The System is PRIVATE: NPCs cannot see, hear or react to its notifications unless the story ` +
      `deliberately reveals it. Never let an NPC respond to a System box.`
    );
  }
  lines.push(
    `Notifications: present System alerts as bracketed boxes on their own lines — [System: ...] — for ` +
    `level-ups, new quests, quest completion/failure, skill acquisition/level-ups and significant loot. ` +
    `Inside a box never use square brackets; quote skill/item names instead. Keep boxes short and game-like.`
  );
  lines.push(
    `Progression: the ENGINE derives Level from XP and grants stat points — narrate XP gains, never ` +
    `invent levels. The player allocates stat points by telling the System; honor allocations exactly. ` +
    `Skills are acquired through practice, observation or instruction and grow with use (proficiency); ` +
    `the engine tracks their levels.`
  );
  lines.push(
    `Quests arise from the situation (survival, requests, mysteries, training); give each a clear ` +
    `objective and a fitting reward (XP, items, stat points, skills). The System may issue tutorial or ` +
    `emergency quests at dire moments, and penalties when its voice calls for them.`
  );
  lines.push(
    `Run the game fairly: rewards match the challenge; death is possible but the System warns at ` +
    `critical HP. The System never acts for ${name} and never solves the scene — it informs, rewards ` +
    `and challenges.`
  );
  return lines.join("\n");
}

// EPHEMERAL depth-0 state note (like rpgStateNote/isekaiNote): level/XP, stat
// points, skills and the pending level-up announcement. Never persisted, never
// in the system prefix.
export function gamerStateNote(chat) {
  const g = chat && chat.gamer;
  if (!g || !g.enabled) return "";
  const stats = (chat.rpg && chat.rpg.stats) || [];
  const xp = (stats.find((s) => /^xp$/i.test(s.name)) || {}).cur || 0;
  const sp = (stats.find((s) => /^stat points?$/i.test(s.name)) || {}).cur || 0;
  const { level, into, need } = levelFromXp(xp);
  const bits = [`Level ${level} (${into}/${need} XP to next)`, `unspent stat points: ${sp}`];
  if (g.skills && g.skills.length) {
    bits.push("skills: " + g.skills.map((s) => `${s.name} Lv.${s.level} (${s.prof}/${s.profMax})`).join(", "));
  }
  if (g.pendingAnnounce) {
    bits.push(
      `LEVEL UP ${g.pendingAnnounce.from} → ${g.pendingAnnounce.to} (+${g.pendingAnnounce.points} stat points) — ` +
      `present the System notification in THIS reply`
    );
  }
  bits.push(g.privateHud ? "the System is the player's PRIVATE HUD — NPCs do not perceive it" : "the System is known to the world");
  return `[Gamer state — ${bits.join(". ")}.]`;
}
