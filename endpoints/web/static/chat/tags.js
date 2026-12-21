// Roleplay Chat — automatic tag extraction (pure logic, no DOM, no server).
// Tags are derived locally from an entity's text: genre cues, proper nouns
// (names/places) and frequent content words. Deterministic, instant, free.
// Every record carries tags:[]; the app backfills empty ones on load and
// regenerates on demand (the ✨ Auto button in each editor).

const STOPWORDS = new Set((
  "the a an and or but if then else when while of in on at by for with from to " +
  "into onto upon over under above below between among through during before after " +
  "is am are was were be been being have has had do does did will would shall should " +
  "can could may might must not no nor so than too very just also only own same same " +
  "this that these those it its he she they them his her their we you your i me my " +
  "mine ours yours who whom which what where why how all any both each few more most " +
  "other some such as until unless since because although though however therefore " +
  "there here now ever never always often sometimes usually really quite rather " +
  "about against without within toward towards across along around behind beside " +
  "near far again once twice thus hence meanwhile otherwise instead besides " +
  "character characters user persona narrator story scene roleplay chat reply " +
  "message messages assistant system prompt json field fields write writes written " +
  "writing speaking speaks dialogue dialog action actions name names like likes " +
  "said says say telling tells told asks asked asking answers answered answer " +
  "one two three first second next last new old good bad great small large little " +
  "big long short high low way ways thing things something anything nothing " +
  "everything someone anyone everyone nobody people person man woman men women " +
  "get gets got getting go goes going gone come comes coming came make makes " +
  "making made take takes taking took know knows knowing known think thinks " +
  "thinking thought see sees seeing seen look looks looking looked feel feels " +
  "feeling felt want wants wanted need needs needed give gives giving gave " +
  "find finds finding found tell work works working worked call calls called " +
  "try tries trying tried leave leaves leaving left keep keeps keeping kept " +
  "let lets letting begin begins beginning began seem seems seemed seeming " +
  "help helps helping helped show shows showing showed hear hears hearing heard " +
  "play plays playing played run runs running ran move moves moving moved " +
  "live lives living lived believe believes believing believed hold holds " +
  "holding held bring brings bringing brought happen happens happening happened " +
  "write wrote speak spoke sit sits sitting sat stand stands standing stood " +
  "lose loses losing lost pay pays paying paid meet meets meeting met include " +
  "includes including included continue continues continuing continued set sets " +
  "setting learn learns learning learned change changes changing changed lead " +
  "leads leading led understand understands understanding understood watch " +
  "watches watching watched follow follows following followed stop stops " +
  "stopping stopped create creates creating created speak read reads reading " +
  "spend spends spending spent grow grows growing grew open opens opening opened " +
  "walk walks walking walked win wins winning won offer offers offering offered " +
  "remember remembers remembering remembered love loves loving loved consider " +
  "considers considering considered appear appears appearing appeared buy buys " +
  "buying bought wait waits waiting waited serve serves serving served die dies " +
  "dying died send sends sending sent expect expects expecting expected build " +
  "builds building built stay stays staying stayed fall falls falling fell cut " +
  "cuts cutting reach reaches reaching reached kill kills killing killed remain " +
  "remains remaining remained suggest suggests suggesting suggested raise raises " +
  "raising raised pass passes passing passed sell sells selling sold require " +
  "requires requiring required report reports reporting reported decide decides " +
  "deciding decided pull pulls pulling pulled"
).split(/\s+/));

// Canonical genre/theme tag -> cue words (matched on word boundaries).
const GENRE_CUES = {
  fantasy: ["dragon", "dragons", "magic", "magical", "wizard", "witch", "elf", "elves",
    "dwarf", "kingdom", "sword", "sorcery", "enchanted", "quest", "guild", "mana",
    "spell", "spells", "fae", "goblin", "orc", "medieval", "castle", "throne"],
  "sci-fi": ["spaceship", "starship", "android", "cyborg", "colony", "laser", "plasma",
    "hologram", "asteroid", "orbit", "galaxy", "nebula", "terraform", "mech", "mecha",
    "hyperdrive", "starfleet", "robot", "robots", "ai", "cyberpunk", "neon"],
  horror: ["ghost", "ghosts", "haunted", "haunting", "demon", "demons", "cursed",
    "curse", "blood", "gore", "zombie", "vampire", "werewolf", "nightmare", "dread",
    "eldritch", "occult", "ritual", "sacrifice", "creepy", "macabre"],
  mystery: ["detective", "clue", "clues", "murder", "murdered", "suspect", "alibi",
    "investigation", "inspector", "noir", "conspiracy", "evidence", "whodunit",
    "heist", "smuggling", "smuggler"],
  romance: ["romance", "romantic", "kiss", "kisses", "date", "dating", "lover",
    "lovers", "wedding", "marriage", "flirt", "flirting", "heartbreak", "soulmate",
    "courtship", "beloved"],
  adventure: ["expedition", "explorer", "jungle", "ruins", "treasure", "map", "voyage",
    "sailing", "ship", "pirate", "pirates", "island", "mountain", "wilderness",
    "survival", "journey", "caravan"],
  "slice-of-life": ["cafe", "coffee", "school", "classroom", "office", "apartment",
    "neighborhood", "bakery", "bookstore", "university", "college", "roommate",
    "commute", "grocery", "weekend", "hobby"],
  historical: ["samurai", "ronin", "viking", "vikings", "pharaoh", "legion",
    "centurion", "musket", "regency", "victorian", "edict", "shogun", "dynasty",
    "plague", "crusade", "galleon"],
  western: ["saloon", "sheriff", "outlaw", "revolver", "ranch", "cattle", "desert",
    "stagecoach", "gunslinger", "marshal", "frontier", "dust"],
  comedy: ["absurd", "ridiculous", "sitcom", "prank", "slapstick", "parody", "spoof",
    "bumbling", "chaotic", "hijinks"],
  political: ["court", "intrigue", "senate", "council", "ambassador", "treaty",
    "rebellion", "revolution", "espionage", "spy", "diplomat", "faction", "throne"],
  "post-apocalyptic": ["wasteland", "fallout", "radiation", "mutant", "bunker",
    "scavenger", "ruined", "collapse", "outbreak", "quarantine", "scarcity"],
};

export function normalizeTag(s) {
  return String(s || "").toLowerCase().trim()
    .replace(/[^\w\s'-]/g, "")
    .replace(/\s+/g, " ")
    .slice(0, 32)
    .trim();
}

// Core extraction. `text` is the entity's combined prose; opts.exclude names
// to skip (the entity's own name), opts.max caps the result (default 6).
export function extractTags(text, { exclude = [], max = 6 } = {}) {
  const raw = String(text || "");
  if (!raw.trim()) return [];
  const lower = raw.toLowerCase();
  const excl = new Set(exclude.map((e) => normalizeTag(e)).filter(Boolean));

  // 1. Genre cues (word-boundary hits, scored by count).
  const genreScores = [];
  for (const [tag, cues] of Object.entries(GENRE_CUES)) {
    let n = 0;
    for (const cue of cues) {
      const re = new RegExp("\\b" + cue.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + "\\b", "g");
      const m = lower.match(re);
      if (m) n += m.length;
    }
    if (n > 0) genreScores.push([tag, n]);
  }
  genreScores.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

  // 2. Proper nouns: capitalized words (and adjacent capitalized pairs) that
  //    are not stopwords / sentence-start boilerplate. Names and places.
  const proper = new Map();
  const capRe = /\b([A-Z][a-zA-Z'-]{2,})(?:\s+([A-Z][a-zA-Z'-]{2,}))?\b/g;
  let m;
  while ((m = capRe.exec(raw)) !== null) {
    const one = normalizeTag(m[1]);
    const two = m[2] ? normalizeTag(m[1] + " " + m[2]) : null;
    for (const cand of [two, one]) {
      if (!cand || excl.has(cand)) continue;
      const words = cand.split(" ");
      if (words.some((w) => STOPWORDS.has(w))) continue;
      if (cand.length < 4) continue;
      proper.set(cand, (proper.get(cand) || 0) + 1);
    }
  }
  const properRanked = [...proper.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([t]) => t);

  // 3. Frequent content words.
  const freq = new Map();
  for (const w of lower.match(/[a-z][a-z'-]{3,}/g) || []) {
    if (STOPWORDS.has(w) || excl.has(w)) continue;
    freq.set(w, (freq.get(w) || 0) + 1);
  }
  const keywords = [...freq.entries()]
    .filter(([, n]) => n >= 2)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([t]) => t);

  // Merge: up to 2 genres + up to 2 proper nouns, fill with keywords.
  const out = [];
  const push = (t) => {
    const n = normalizeTag(t);
    if (n && !out.includes(n) && !excl.has(n) && out.length < max) out.push(n);
  };
  for (const [t] of genreScores.slice(0, 2)) push(t);
  for (const t of properRanked.slice(0, 2)) push(t);
  for (const t of keywords) push(t);
  // If nothing scored (very short text), fall back to the longest words.
  if (!out.length) {
    for (const w of [...freq.keys()].sort((a, b) => b.length - a.length)) push(w);
  }
  return out;
}

const slice = (s, n) => String(s || "").slice(0, n);

export function tagsForChat(chat, characters = []) {
  const parts = [chat.title, chat.universe];
  const opening = (chat.messages || []).find((m) => m.role === "assistant" && m.kind !== "summary");
  if (opening) parts.push(slice(opening.content, 600));
  const firstUser = (chat.messages || []).find((m) => m.role === "user" && m.kind !== "summary");
  if (chat.mode === "assistant") {
    parts.push(chat.systemPrompt, firstUser ? slice(firstUser.content, 400) : "");
  }
  for (const c of characters) {
    parts.push(c.name, slice(c.description, 200), slice(c.scenario, 200));
  }
  return extractTags(parts.filter(Boolean).join("\n"), {
    exclude: [chat.title],
  });
}

export function tagsForCharacter(c) {
  return extractTags(
    [c.description, c.personality, c.scenario, slice(c.backstory, 400)].filter(Boolean).join("\n"),
    { exclude: [c.name] },
  );
}

export function tagsForBook(b) {
  const parts = [b.name];
  for (const e of (b.entries || []).slice(0, 8)) {
    parts.push(e.comment, (e.keys || []).join(" "), slice(e.content, 300));
  }
  return extractTags(parts.filter(Boolean).join("\n"), { exclude: [b.name] });
}

export function tagsForPersona(p) {
  return extractTags(p.description || "", { exclude: [p.name] });
}