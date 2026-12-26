// Roleplay Chat — Generate Character.
// Generates a full character from a user prompt via the chat LLM (fork or
// BeaverNet — any endpoint). The hard part is UNIQUENESS: LLMs converge on the
// same names/archetypes/phrases when asked to "be creative". We force variation
// three ways, all client-side:
//   1. A fresh random MANDATORY seed each call — a unique name drawn from large
//      curated first-name/surname pools (always plausible, pronounceable people,
//      never random syllable mashups) plus random concrete details (archetype+twist,
//      object, habit, fear, secret, ...) drawn from large pools. The prompt itself
//      differs every call, so the model cannot fall back to its favourite defaults.
//   2. An AVOID-LIST of recent generations (per user, localStorage) injected as
//      "do not reuse these names / core concepts".
//   3. Elevated sampling (temperature + frequency/presence penalties) and a random
//      per-request `seed` (the fork's MTP accept walk honours it).

// ---------------------------------------------------------------- pools

// Curated real-world name pools (many cultures, both given-name styles). Every
// combination is a plausible, pronounceable person — the old syllable-mashup
// generator produced gibberish like "Thraesknd" that the prompt then forced on
// the model verbatim. First × surname keeps the combinatorial space huge (~40k)
// so the uniqueness engine still works. No stock fantasy names (Elara, Kael, ...).
const FIRST_NAMES = [
  "Ada", "Agnes", "Alden", "Amara", "Anika", "Anton", "Arjun", "Arun", "Asha", "Astrid",
  "Beatrice", "Bruno", "Carmen", "Cedric", "Clara", "Dalia", "Daphne", "Desmond", "Diego", "Dmitri",
  "Edgar", "Edith", "Emil", "Erik", "Esme", "Felix", "Florence", "Franklin", "Freya", "Greta",
  "Gilbert", "Gwendolyn", "Harriet", "Hassan", "Hana", "Haruto", "Horace", "Ibrahim", "Imogen", "Ines",
  "Ingrid", "Isaac", "Ivan", "Jasper", "Jiwon", "Josephine", "Jun", "Kaito", "Karim", "Kathleen",
  "Kenji", "Kenneth", "Kiran", "Laila", "Lakshmi", "Lars", "Leila", "Leonard", "Lillian", "Lin",
  "Lukas", "Mabel", "Marcus", "Marek", "Martin", "Mateo", "Mei", "Meera", "Milan", "Min",
  "Ming", "Mira", "Nadia", "Nalini", "Naomi", "Neville", "Noor", "Nora", "Oliver", "Opal",
  "Oscar", "Otto", "Pavel", "Percival", "Petra", "Philippa", "Priya", "Quentin", "Quinton", "Rafael",
  "Rania", "Ren", "Rohan", "Rosa", "Rosalind", "Rowena", "Samir", "Sanjay", "Sana", "Seoyeon",
  "Silas", "Simon", "Sora", "Sven", "Tabitha", "Talia", "Taro", "Theodora", "Tomas", "Ursula",
  "Vera", "Vernon", "Viktor", "Vivian", "Walter", "Wei", "Winifred", "Xavier", "Ximena", "Yasmin",
  "Yolanda", "Yuki", "Yusuf", "Zachary", "Zora", "Zhen", "Lan", "Fang", "Hui", "Shan",
  "Tao", "Yun", "Chao", "Fei", "Hong", "Jian", "Ning", "Peng", "Rong", "Ting",
  "Xiang", "Yong", "Akira", "Emi", "Hanae", "Soojin", "Minjun", "Doyun", "Haeun", "Aisha",
  "Bao", "Chen", "Dai", "Dev", "Gang", "Iman", "Joon", "Kang", "Liang", "Meng",
  "Qiang", "Sheng", "Xiu", "Aldous", "Barnaby", "Cordelia", "Dorian", "Elsie", "Fabian", "Gideon",
  "Helena", "Idris", "Johanna", "Kasper", "Lorena", "Magnus", "Oren", "Paloma", "Rupert", "Anouk",
  "Saskia", "Tobias", "Ulrika", "Valentin", "Wilhelmina", "Yara", "Zainab", "Amos", "Bianca", "Cyrus",
  "Delia", "Elias", "Farah", "Gustav", "Hilde", "Ivo", "Janneke", "Kofi", "Leander", "Mirela",
  "Nikos", "Orla", "Piotr", "Rasa", "Sander", "Tereza", "Umberto", "Vesna", "Wojtek", "Yevgenia",
];
const SURNAMES = [
  "Abbott", "Abebe", "Alvarez", "Andersen", "Bakker", "Barros", "Bergstrom", "Bianchi", "Caldwell", "Carvalho",
  "Castillo", "Costa", "Delgado", "Diallo", "Dominguez", "Duarte", "Eggers", "Eriksen", "Espinoza", "Farouk",
  "Ferreira", "Fischer", "Fontaine", "Gallagher", "Gonzalez", "Gruber", "Gutierrez", "Haddad", "Halvorsen", "Hansen",
  "Herrera", "Ibarra", "Ibrahim", "Iglesias", "Ishikawa", "Jansen", "Jimenez", "Johansson", "Jorgensen", "Keller",
  "Kimura", "Kowalski", "Krause", "Larsen", "Lindqvist", "Lombardi", "Lopez", "Marchetti", "Mendez", "Morales",
  "Moreau", "Nakamura", "Nasser", "Nielsen", "Novak", "Okafor", "Okonkwo", "Olsen", "Ortega", "Park",
  "Pereira", "Petrov", "Popescu", "Quintero", "Quiroga", "Qureshi", "Rahman", "Ramirez", "Reyes", "Rossi",
  "Sandoval", "Sato", "Silva", "Suzuki", "Takahashi", "Tanaka", "Thakur", "Torres", "Ueda", "Uddin",
  "Urbina", "Vargas", "Vasquez", "Vega", "Volkov", "Wagner", "Watanabe", "Whitlock", "Wojcik", "Xu",
  "Yamada", "Yamamoto", "Yilmaz", "Youssef", "Zaman", "Zapata", "Zhang", "Zhou", "Adler", "Baptiste",
  "Baraka", "Beaumont", "Bergman", "Castellanos", "Chowdhury", "Cruz", "Dabrowski", "Devi", "Egede", "Escobar",
  "Farkas", "Fuentes", "Gamage", "Guerrero", "Halim", "Horvat", "Huynh", "Ivanova", "Jensen", "Kaur",
  "Kovacs", "Lindgren", "Machado", "Mensah", "Molina", "Nakagawa", "Navarro", "Nguyen", "Oliveira", "Paredes",
  "Pham", "Pinto", "Radic", "Rios", "Salazar", "Santos", "Sharma", "Sokolov", "Sorensen", "Tran",
  "Valdez", "Villanueva", "Yoshida", "Zielinski", "Abara", "Bello", "Chandra", "Dlamini", "Eze", "Fonseca",
  "Ginting", "Hakim", "Iyer", "Jurado", "Kone", "Lestari", "Mbeki", "Ncube", "Ochoa", "Perera",
  "Rahimi", "Sesay", "Tadesse", "Umar", "Wijaya", "Yeboah", "Zewde", "Almeida", "Bravo", "Cabrera",
  "Dantas", "Esteves", "Fialho", "Gomes", "Horta", "Inacio", "Jardim", "Lacerda", "Macedo", "Nogueira",
  "Osorio", "Pinheiro", "Queiroz", "Ribeiro", "Sampaio", "Tavares", "Vieira", "Xavier", "Abiodun", "Balogun",
  "Chukwu", "Diop", "Emeka", "Fofana", "Gueye", "Keita", "Mwangi", "Ndiaye", "Okeke", "Sarr",
  "Traore", "Achebe", "Adeyemi", "Banda", "Chirwa", "Dube", "Gondo", "Moyo", "Nkomo", "Sibanda",
];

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

// A curated first-name + surname draw: huge combinatorial space (~40k), so names
// rarely repeat — and every result is a plausible, pronounceable person.
export function randomName() {
  return pick(FIRST_NAMES) + " " + pick(SURNAMES);
}

// Naming-quality rule appended to EVERY generator's system prompt. The mandatory
// seed name is already a real name; this governs any OTHER names the model invents
// (lorebook NPCs/places, scenario briefs, relationships, director introductions).
const NAME_RULE =
  " Every personal name you invent must be a plausible, pronounceable human name " +
  "(real-world style, any culture, or lightly stylized) — never random letter strings, " +
  "unpronounceable syllable mashups, or keyboard-mash names. Place, faction and title " +
  "names must likewise be pronounceable words, not letter salad.";

// Extract an explicitly requested name from a free-text idea, e.g.
// "generate a character named Mara Voss who is a genius", "his name is
// Tomas", "called Joon", or a leading "Mara Voss, a ...". Conservative:
// only capitalized person-name shapes match, so ordinary ideas return null
// and the random seed name is used. The caller's requested name always wins
// over the random seed.
export function extractRequestedName(text) {
  const t = String(text || "");
  if (!t.trim()) return null;
  const NAME = "([A-Z][A-Za-z'’\\-]*)(?:\\s+([A-Z][A-Za-z'’\\-]*))?";
  const patterns = [
    new RegExp(`\\bnam(?:e|ed)\\s+is\\s*["“‘']?${NAME}`, "i"),
    new RegExp(`\\bnam(?:e|ed)\\s+["“‘']?${NAME}`, "i"),
    new RegExp(`\\bcalled\\s+["“‘']?${NAME}`, "i"),
    new RegExp(`^["“‘']?${NAME}["”’']?\\s*[,—–:]`),
  ];
  const stop = new Set(["A", "The", "This", "That", "He", "She", "It", "His", "Her", "My"]);
  for (const re of patterns) {
    const m = t.match(re);
    if (m) {
      const first = m[1], second = m[2];
      if (first && !stop.has(first)) {
        const name = second && !stop.has(second) ? `${first} ${second}` : first;
        return name.length <= 80 ? name : null;
      }
    }
  }
  return null;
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
  const system = (idea
    ? "You are a character designer for interactive roleplay. You invent vivid, specific, " +
      "believable characters. The user's CORE CONCEPT is mandatory: the character must BE that " +
      "concept, never a different one. You NEVER reuse stock fantasy names (Elara, Kael, Lyra, " +
      "Thorne, Seraphina, etc.). You avoid anything on the AVOID list. You output ONLY a single " +
      "JSON object, no prose, no code fences."
    : "You are a character designer for interactive roleplay. You invent vivid, specific, " +
      "believable characters. You NEVER reuse stock fantasy names (Elara, Kael, Lyra, Thorne, " +
      "Seraphina, etc.) or generic archetypes. You always incorporate the REQUIRED elements " +
      "exactly, and you avoid anything on the AVOID list. You output ONLY a single JSON object, " +
      "no prose, no code fences.") + NAME_RULE;
  // With a user idea, archetype + twist are identity-level random draws:
  // they hijack the concept (e.g. a letter/mission twist replacing the
  // requested character). Drop them there; keep texture-only details.
  const details =
    (idea ? "" : `- Core concept: ${seed.archetype} ${seed.twist}.\n`) +
    `- They carry/keep: ${seed.object}.\n` +
    `- A habit: ${seed.habit}.\n` +
    `- A private fear: ${seed.fear}.\n` +
    `- A secret: ${seed.secret}.\n` +
    `- A flaw: ${seed.flaw}.\n` +
    `- A driving motivation: ${seed.motivation}.\n` +
    `- Manner of speech: ${seed.voice}.\n` +
    `- A physical detail: ${seed.appearance}.\n` +
    `- Their world/setting leans toward: ${seed.setting}.\n`;
  const required = idea
    ? `CORE CONCEPT (mandatory — the character MUST be this):\n${idea}\n\n` +
      `- Name: use exactly "${seed.name}".\n` +
      `\nFLAVOR DETAILS (random texture, NOT identity): weave in the ones that fit the core ` +
      `concept; adapt or drop any that conflicts with it. No flavor detail may change who the ` +
      `character is — the core concept decides that. Do not invent a mission, quest, letter, ` +
      `delivery or obligation unless the core concept states one.\n` +
      details
    : `REQUIRED ELEMENTS (incorporate ALL of them, naturally):\n` +
      `- Name: use exactly "${seed.name}".\n` +
      details;
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these names or core concepts from recent characters:\n` +
      avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  const userIdea = idea
    ? ""
    : `\nNo specific idea was given — invent freely around the required elements.\n`;
  const schema =
    `\nReturn ONLY a JSON object with exactly these string fields:\n` +
    `{\n` +
    `  "name": "${seed.name}",\n` +
    `  "description": "${idea
      ? "5-8 sentences grounded FIRST in the core concept: who they are NOW — occupation, current situation, reputation, and what brings them into contact with the user; weave in the object, secret and motivation where they fit"
      : "5-8 sentences: who they are NOW — occupation, current situation, reputation, and what brings them into contact with the user; weave in the object, secret and motivation"}",\n` +
    `  "backstory": "4-7 sentences of formative history: where they came from, the events that shaped them, how the kept object and the secret entered their life, what they lost or left behind",\n` +
    `  "personality": "5-8 sentences of outward behaviour: how they speak, act and treat strangers vs friends vs enemies; habits, values, pet peeves, how the flaw shows in daily life (the mask)",\n` +
    `  "speechStyle": "3-5 sentences: vocabulary, rhythm, verbal tics and what they never say; include 2-3 short signature lines they actually use",\n` +
    `  "innerPersonality": "4-6 sentences: the private self beneath the mask — hidden fears, contradictions, what they want but never admit, what happens under pressure, and what could crack the mask open",\n` +
    `  "relationships": "3-5 sentences: concrete ties to other people, groups or places — allies, rivals, debts, family, obligations; name them and say what each tie costs or gives",\n` +
    `  "appearance": "head-to-toe physical description for image generation: face, hair, build, posture, clothing, distinctive marks, including the required physical detail",\n` +
    `  "outfitHomewear": "1-2 sentences: what they wear at home or off duty — comfort, habits, condition of the clothes",\n` +
    `  "outfitWorkwear": "1-2 sentences: what they wear for work or their public role — uniform, trade dress, how they keep it",\n` +
    `  "outfitSleepwear": "1-2 sentences: what they sleep in",\n` +
    `  "outfitTops": "1-2 sentences: the tops they favor — shirts, jackets, sweaters; colors, fabrics, fit",\n` +
    `  "outfitBottoms": "1-2 sentences: the bottoms they favor — trousers, skirts, shorts; colors, fabrics, fit",\n` +
    `  "accessories": "1-2 sentences: jewelry, watches, bags, hats, signature carried pieces and what they mean to them",\n` +
    `  "favoriteFoods": "1-2 sentences: favorite foods and drinks, and why",\n` +
    `  "dislikedFoods": "1-2 sentences: foods and drinks they dislike or refuse, and why",\n` +
    `  "scenario": "3-5 sentences: the scene/setting they are met in — place, time, atmosphere, sensory detail, what is happening right now",\n` +
    `  "firstMessage": "an in-character opening of 150-300 words: action + dialogue + sensory detail, in their voice and speech style, greeting the user and ending at a natural point for the user to answer; never speak or act for the user",\n` +
    `  "exampleDialogue": "4-6 short <START> exchanges showing their range: warm, guarded, angry, amused, and one where the mask slips; use their speech style",\n` +
    `  "tags": "3-6 comma-separated lowercase tags"\n` +
    `}\n` +
    `Keep every field specific and concrete; no clichés, no purple prose. The innerPersonality ` +
    `must genuinely differ from (and may contradict) the outward personality. Write enough detail ` +
    `that another writer could play this character consistently without inventing anything.`;
  return [
    { role: "system", content: system },
    { role: "user", content: required + avoidBlock + userIdea + schema },
  ];
}

// ---------------------------------------------------------------- parse

// LLM replies (Muse-Glimmer especially) often carry ALMOST-valid JSON:
// literal newlines/tabs inside string values and trailing commas. sanitizeJson
// repairs those failure modes without altering content: literal control
// chars inside strings, trailing commas, and UNESCAPED inner double quotes
// (dialogue-heavy replies: `"He said "hello" to me"`). A quote inside a
// string only closes it when the next non-whitespace character is a JSON
// structural token (, } ] :) or end-of-input; otherwise it is content and
// gets escaped.
export function sanitizeJson(s) {
  let out = "";
  let inStr = false;
  let esc = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (inStr) {
      if (esc) { out += ch; esc = false; continue; }
      if (ch === "\\") { out += ch; esc = true; continue; }
      if (ch === '"') {
        let j = i + 1;
        while (j < s.length && /\s/.test(s[j])) j++;
        const nx = s[j];
        if (nx === undefined || nx === "," || nx === "}" || nx === "]" || nx === ":") {
          out += ch; inStr = false;
        } else {
          out += '\\"';
        }
        continue;
      }
      const code = ch.charCodeAt(0);
      if (code < 0x20) {
        out += ch === "\n" ? "\\n" : ch === "\r" ? "\\r" : ch === "\t" ? "\\t"
          : "\\u" + code.toString(16).padStart(4, "0");
        continue;
      }
      out += ch;
      continue;
    }
    if (ch === '"') { inStr = true; out += ch; continue; }
    if (ch === ",") {
      // Trailing comma: the next non-whitespace character closes a scope.
      let j = i + 1;
      while (j < s.length && /\s/.test(s[j])) j++;
      if (s[j] === "}" || s[j] === "]") continue;
    }
    out += ch;
  }
  return out;
}

// Extract + parse the outermost JSON object from a model reply (tolerates
// code fences / preamble, repairs literal control chars + trailing commas).
// On failure the error carries a snippet around the parse position.
export function extractJsonObj(text, what = "reply") {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  const end = s.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error(`No JSON object in the ${what}.`);
  s = s.slice(start, end + 1);
  try { return JSON.parse(s); } catch { /* repair below */ }
  try { return JSON.parse(sanitizeJson(s)); }
  catch (e) {
    const m = /position (\d+)/i.exec(e.message || "");
    const pos = m ? Math.min(parseInt(m[1], 10), s.length) : -1;
    const snip = pos >= 0
      ? ` near position ${pos}: …` + s.slice(Math.max(0, pos - 80), pos + 80).replace(/\s+/g, " ") + "…"
      : "";
    const err = new Error(`The ${what} was not valid JSON.${snip}`);
    err.rawReply = text;
    throw err;
  }
}

// Parse a next-action choice list from a model reply: JSON {"choices":[...]}
// (or a bare JSON array) preferred; falls back to numbered/bulleted lines
// ("1) ...", "1. ...", "- ..."). Returns up to 4 non-empty trimmed strings.
export function parseChoices(text) {
  let arr = null;
  const raw = String(text || "").trim()
    .replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  try {
    const v = extractJsonObj(raw, "choices");
    if (v && Array.isArray(v.choices)) arr = v.choices;
  } catch { /* not a JSON object — try a bare array / numbered lines below */ }
  if (!arr && raw.startsWith("[")) {
    try { const v = JSON.parse(raw); if (Array.isArray(v)) arr = v; } catch { /* lines */ }
  }
  if (!arr) {
    arr = [];
    for (const line of raw.split("\n")) {
      const m = line.match(/^\s*(?:\d+\s*[).:]|[-*])\s*(.+?)\s*$/);
      if (m && m[1]) arr.push(m[1]);
    }
  }
  return arr
    .map((x) => String(typeof x === "string" ? x : (x && (x.text || x.choice)) || "").trim())
    .filter(Boolean)
    .slice(0, 4);
}

// Rewrite every word-boundary occurrence of the model's invented name in a
// string field to the expected name (possessive included: "Mara's" -> "X's").
// The full name goes first; then the bare first name alone ("Zed's workshop")
// when it is distinctive enough (>= 3 chars, not a stop word) — the model
// often drops the surname mid-prose.
function renameInField(text, from, to) {
  if (!text || !from || from === to) return text;
  const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const swap = (m) => to + (m.endsWith("'s") ? "'s" : "");
  let out = text.replace(new RegExp(`\\b${esc(from)}(?:'s)?\\b`, "g"), swap);
  const first = String(from).split(/\s+/)[0];
  if (first && first.length >= 3 && !/^(The|A|He|She|It|His|Her|My|One|Two)$/.test(first)) {
    out = out.replace(new RegExp(`\\b${esc(first)}(?:'s)?\\b`, "g"), swap);
  }
  return out;
}

// Extract the JSON object from a model reply (tolerates code fences / preamble).
export function parseGenCharacter(text, expectedName = "") {
  const obj = extractJsonObj(text);
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  // The requested/seed name always wins: models drift to their own names
  // despite "use exactly ..." instructions. The drift is not just the name
  // field — the model writes its invented name through the description,
  // firstMessage, dialogue... so rewrite it everywhere when it differs.
  const modelName = str(obj.name, 80);
  const name = str(expectedName, 80) || modelName;
  if (!name) throw new Error("The generated character has no name.");
  const fix = (v, max) => renameInField(str(v, max), modelName, name);
  return {
    name,
    description: fix(obj.description, 20000),
    backstory: fix(obj.backstory, 10000),
    personality: fix(obj.personality, 10000),
    speechStyle: fix(obj.speechStyle, 10000),
    innerPersonality: fix(obj.innerPersonality, 10000),
    relationships: fix(obj.relationships, 10000),
    appearance: fix(obj.appearance, 10000),
    outfitHomewear: fix(obj.outfitHomewear, 10000),
    outfitWorkwear: fix(obj.outfitWorkwear, 10000),
    outfitSleepwear: fix(obj.outfitSleepwear, 10000),
    outfitTops: fix(obj.outfitTops, 10000),
    outfitBottoms: fix(obj.outfitBottoms, 10000),
    accessories: fix(obj.accessories, 10000),
    favoriteFoods: fix(obj.favoriteFoods, 10000),
    dislikedFoods: fix(obj.dislikedFoods, 10000),
    scenario: fix(obj.scenario, 10000),
    firstMessage: fix(obj.firstMessage, 20000),
    exampleDialogue: fix(obj.exampleDialogue, 20000),
    tags: str(obj.tags, 400).split(",").map((t) => t.trim().toLowerCase()).filter(Boolean).slice(0, 8),
  };
}

// A short fingerprint for the avoid-list: name + the core of the description.
export function fingerprint(char) {
  const core = (char.description || char.personality || "").replace(/\s+/g, " ").slice(0, 90);
  return `${char.name} — ${core}`;
}

// ---------------------------------------------------------------- persona generation

// The persona is the character the USER plays ({{user}} / {{persona}}). Same
// uniqueness engine as character generation: a fresh mandatory seed + an
// avoid-list of recent personas. Human-detail pools (habit/fear/secret/voice/
// flaw/motivation/appearance) are shared with character generation.

const PERSONA_ORIGINS = [
  "a ship's cook between voyages", "an apprentice cartographer far from home",
  "a retired town guard", "a traveling apothecary", "a dockside bookkeeper",
  "an orchard keeper's youngest child", "a former seminary student",
  "a miller's widow who took over the mill", "a courier who knows every back road",
  "a lighthouse keeper's daughter", "a bankrupt innkeeper", "a self-taught bone-setter",
  "a ferry hand saving for a boat of their own", "an archive clerk who reads too much",
  "a shepherd who walked to the city", "a clockmaker's runaway apprentice",
];
const PERSONA_TRAITS = [
  "dryly funny and slow to trust", "earnest and easily embarrassed",
  "calm in a crisis, restless in peace", "proud of their competence, bad at asking help",
  "warm to strangers, guarded about themselves", "observant and quietly stubborn",
  "cheerful on the surface, tired underneath", "blunt, fair, and allergic to flattery",
  "curious to a fault, cautious with their heart", "polite, precise, and secretly reckless",
];
const PERSONA_SKILLS = [
  "can mend almost anything mechanical", "reads people faster than they read books",
  "knows the local history nobody wrote down", "cooks a meal out of nothing",
  "navigates by stars and landmarks", "speaks three trade languages badly but fluently enough",
  "keeps accounts that always balance", "knows which officials can be trusted and which cannot",
  "can calm a frightened animal or person", "remembers every face they have ever seen",
];
const PERSONA_HOOKS = [
  "they came here following a rumor about someone they lost",
  "they are delivering something they were told not to open",
  "they fled a debt and the debt found them anyway",
  "they answered a letter that was not meant for them",
  "they are the only witness to something important",
  "they came to buy back what their family sold",
  "they are looking for work that does not exist anymore",
  "they promised a dying friend they would finish one task",
];

export function drawPersonaSeed() {
  return {
    name: randomName(),
    origin: pick(PERSONA_ORIGINS),
    trait: pick(PERSONA_TRAITS),
    skill: pick(PERSONA_SKILLS),
    habit: pick(HABITS),
    fear: pick(FEARS),
    secret: pick(SECRETS),
    voice: pick(VOICES),
    flaw: pick(FLAWS),
    motivation: pick(MOTIVATIONS),
    appearance: pick(APPEARANCE),
    hook: pick(PERSONA_HOOKS),
  };
}

// Build the chat messages for one persona generation. `avoid` is a list of
// recent persona fingerprints ("Name — core concept") the model must not reuse.
export function buildPersonaGenMessages(userPrompt, seed, avoid = []) {
  const idea = (userPrompt || "").trim();
  // With a user idea, origin + hook are identity-level random draws (they
  // decide background and what brings the character into the story): drop
  // them there, keep texture-only details.
  const details =
    (idea ? "" : `- Background: ${seed.origin}.\n`) +
    `- Core temperament: ${seed.trait}.\n` +
    `- A practical skill: ${seed.skill}.\n` +
    `- A habit: ${seed.habit}.\n` +
    `- A private fear: ${seed.fear}.\n` +
    `- A secret: ${seed.secret}.\n` +
    `- A flaw: ${seed.flaw}.\n` +
    `- A driving motivation: ${seed.motivation}.\n` +
    `- Manner of speech: ${seed.voice}.\n` +
    `- A physical detail: ${seed.appearance}.\n` +
    (idea ? "" : `- What brings them into the story: ${seed.hook}.\n`);
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these names or core concepts from recent personas:\n` +
      avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  if (idea) {
    // Idea-first: the user's concept IS the persona. The random seed only adds
    // texture — identity-level draws (background, story hook) must yield to the
    // idea, or the mandatory-seed engine silently overwrites it.
    const system =
      "You are a persona designer for interactive roleplay. You invent the character the USER " +
      "plays — their identity in the story, which the narrator must never speak, act or decide for. " +
      "The user's CORE CONCEPT is mandatory: the persona must BE that character, never a different " +
      "one. You NEVER reuse stock fantasy names (Elara, Kael, Lyra, Thorne, Seraphina, etc.). You " +
      "avoid anything on the AVOID list. You output ONLY a single JSON object, no prose, no code fences." +
      NAME_RULE;
    const user =
      `CORE CONCEPT (mandatory — the persona MUST be this):\n${idea}\n\n` +
      `- Name: use exactly "${seed.name}".\n` +
      avoidBlock +
      `\nFLAVOR DETAILS (random texture, NOT identity): weave in the ones that fit the core ` +
      `concept; adapt or drop any that conflicts with it. No flavor detail may change who the ` +
      `character is or what brings them into the story — the core concept decides that. Do not ` +
      `invent a mission, quest, letter, delivery or obligation unless the core concept states one.\n` +
      details +
      `\nReturn ONLY a JSON object with exactly these string fields:\n` +
      `{\n` +
      `  "name": "${seed.name}",\n` +
      `  "description": "5-8 sentences in third person, grounded FIRST in the core concept: who the user's character is NOW — background and current situation, temperament and how they come across, speech manner, a physical detail; weave in the habit, fear, secret, flaw, skill and motivation where they fit; end with what brings them into the story. This text is shown to the narrator as the user's identity, so write a profile, not instructions and not an opening scene"\n` +
      `}\n` +
      `Keep it specific and concrete; no clichés, no purple prose. The secret and fear should ` +
      `genuinely complicate the outward temperament, not just decorate it.`;
    return [
      { role: "system", content: system },
      { role: "user", content: user },
    ];
  }
  const system =
    "You are a persona designer for interactive roleplay. You invent the character the USER " +
    "plays — their identity in the story, which the narrator must never speak, act or decide for. " +
    "You NEVER reuse stock fantasy names (Elara, Kael, Lyra, Thorne, Seraphina, etc.) or generic " +
    "archetypes. You always incorporate the REQUIRED elements exactly, and you avoid anything on " +
    "the AVOID list. You output ONLY a single JSON object, no prose, no code fences." + NAME_RULE;
  const required =
    `REQUIRED ELEMENTS (incorporate ALL of them, naturally):\n` +
    `- Name: use exactly "${seed.name}".\n` +
    details;
  const userIdea = `\nNo specific idea was given — invent freely around the required elements.\n`;
  const schema =
    `\nReturn ONLY a JSON object with exactly these string fields:\n` +
    `{\n` +
    `  "name": "${seed.name}",\n` +
    `  "description": "5-8 sentences in third person: who the user's character is NOW — background and current situation, temperament and how they come across, speech manner, the physical detail; weave in the habit, fear, secret, flaw, skill and motivation; end with what brings them into the story. This text is shown to the narrator as the user's identity, so write a profile, not instructions and not an opening scene"\n` +
    `}\n` +
    `Keep it specific and concrete; no clichés, no purple prose. The secret and fear should ` +
    `genuinely complicate the outward temperament, not just decorate it.`;
  return [
    { role: "system", content: system },
    { role: "user", content: required + avoidBlock + userIdea + schema },
  ];
}

// Extract the persona JSON from a model reply (tolerates code fences/preamble).
export function parseGenPersona(text, expectedName = "") {
  const obj = extractJsonObj(text);
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  // The requested/seed name always wins (see parseGenCharacter) — and the
  // model's invented name is rewritten out of the description too.
  const modelName = str(obj.name, 80);
  const name = str(expectedName, 80) || modelName;
  if (!name) throw new Error("The generated persona has no name.");
  return { name, description: renameInField(str(obj.description, 20000), modelName, name) };
}

export function personaFingerprint(p) {
  const core = (p.description || "").replace(/\s+/g, " ").slice(0, 90);
  return `${p.name} — ${core}`;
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
    "plausible for this world. You output ONLY a single JSON object, no prose, no code fences." +
    NAME_RULE;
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
    `  "description": "3-6 sentences: who they are in THIS story — history, situation, and what brings them into the current scene; grounded in the transcript",\n` +
    `  "backstory": "2-5 sentences of history consistent with the transcript and the world; invent only what fits naturally",\n` +
    `  "personality": "3-6 sentences of outward behaviour — how they speak, act and treat others, as shown or implied by the scene",\n` +
    `  "speechStyle": "2-4 sentences: their way of speaking as heard in the transcript (or a voice that fits their role); include 1-2 short signature lines",\n` +
    `  "innerPersonality": "3-5 sentences: a plausible private self beneath the mask — hidden motives or contradictions consistent with the story",\n` +
    `  "relationships": "2-4 sentences: concrete ties to the other characters, groups or places in this story; grounded in the transcript",\n` +
    `  "appearance": "physical description; use what the transcript describes, infer the rest modestly",\n` +
    `  "outfitHomewear": "what they wear at home or off duty",\n` +
    `  "outfitWorkwear": "what they wear for work or their public role",\n` +
    `  "outfitSleepwear": "what they sleep in",\n` +
    `  "outfitTops": "the tops they favor",\n` +
    `  "outfitBottoms": "the bottoms they favor",\n` +
    `  "accessories": "jewelry, watches, bags, signature carried pieces",\n` +
    `  "favoriteFoods": "favorite foods and drinks",\n` +
    `  "dislikedFoods": "foods and drinks they dislike or refuse",\n` +
    `  "scenario": "their current situation in the scene",\n` +
    `  "firstMessage": "",\n` +
    `  "exampleDialogue": "2-3 short lines in the voice they have shown (or a voice that fits their role)",\n` +
    `  "tags": "3-6 comma-separated lowercase tags"\n` +
    `}\n` +
    `Keep every field specific and concrete; no clichés, no purple prose. firstMessage MUST be an empty string ` +
    `(they are already in the scene). The innerPersonality must genuinely differ from the outward personality. ` +
    `The outfit, accessories and food fields are one short sentence each: use what the transcript shows, infer ` +
    `modestly, and return an empty string where the scene gives no basis.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + avoidBlock + schema },
  ];
}

// Parse a tracked-character profile; the detected name always wins (the model
// may drift) and firstMessage is forced empty (no opening greeting mid-scene).
export function parseTrackedCharacter(text, name) {
  const c = parseGenCharacter(text, name);
  const fixed = String(name || "").trim().slice(0, 80);
  if (fixed) c.name = fixed;
  c.firstMessage = "";
  return c;
}

// ---------------------------------------------------------------- lorebook generation

// Same uniqueness strategy as character generation: a fresh random mandatory
// world seed each call + an avoid-list of recent books, so generated settings
// stay distinct instead of converging on the same stock kingdoms.

const BOOK_GENRES = [
  "low fantasy", "gaslamp fantasy", "gothic horror", "solarpunk", "dieselpunk",
  "space opera", "weird west", "mythic bronze age", "clockwork renaissance",
  "post-collapse coastal", "urban folklore", "high fantasy", "noir mystery",
  "age of sail", "feudal intrigue",
];
const BOOK_ERAS = [
  "an age of fading wonders", "the first decade after a long war",
  "a century of uneasy peace", "the last years of an old empire",
  "a frontier generation", "the turn of an industrial age",
  "a time of plagues and recoveries", "the height of a trade golden age",
];
const BOOK_TONES = [
  "gritty but hopeful", "melancholy and beautiful", "tense and paranoid",
  "warm and communal", "ominous beneath the surface", "wry and weathered",
  "awestruck and vast", "intimate and claustrophobic",
];
const BOOK_CONFLICTS = [
  "a succession crisis nobody wants to name",
  "a resource that is running out",
  "an old treaty about to break",
  "a faith splitting into rival sects",
  "a border that moves in the night",
  "a debt owed by the whole town",
  "a discovery someone wants buried",
  "two families bound by a shared crime",
  "a machine that must never stop",
  "a migration that changes every balance",
];
const BOOK_FACTIONS = [
  "a guild that controls the only safe roads",
  "a dissolved order whose members still meet",
  "a company town's founding family",
  "a smuggling ring with a code of honour",
  "a temple that doubles as a bank",
  "a council of rival craft masters",
  "an exiled court keeping its etiquette",
  "a surveyors' union mapping the unknown",
];
const BOOK_LOCATIONS = [
  "a city built on the bones of an older one",
  "a terraced valley cut off by winter",
  "an archipelago connected by ferries",
  "a caravan crossroads with no law but the well",
  "a drowned district reachable at low tide",
  "a mountain pass fortress turned market",
  "a river delta of floating farms",
  "a capital ringed by abandoned suburbs",
];
const BOOK_CUSTOMS = [
  "a festival that settles debts for one night",
  "a mourning custom involving masks",
  "a greeting that doubles as a warning",
  "a coming-of-age trial tied to the local trade",
  "a taboo about naming the dead",
  "a market day where lies are legal",
  "a hospitality law with deadly exceptions",
  "a calendar of unlucky days everyone plans around",
];
const BOOK_SECRETS = [
  "the founding story is a cover for something older",
  "one respected institution is quietly failing",
  "a protected landmark is slowly moving",
  "the local hero's legend omits a betrayal",
  "a forbidden archive still circulates in copies",
  "the water supply depends on a hidden bargain",
  "a celebrated victory was actually a retreat",
  "someone maintains a lie the whole economy rests on",
];
const BOOK_WONDERS = [
  "a craft that borders on magic",
  "a ruin that predates every record",
  "a natural phenomenon with ritual meaning",
  "a technology nobody fully understands anymore",
  "a creature thought extinct that leaves signs",
  "a place where the usual rules fail",
];

export function drawBookSeed() {
  return {
    genre: pick(BOOK_GENRES),
    era: pick(BOOK_ERAS),
    tone: pick(BOOK_TONES),
    conflict: pick(BOOK_CONFLICTS),
    faction: pick(BOOK_FACTIONS),
    location: pick(BOOK_LOCATIONS),
    custom: pick(BOOK_CUSTOMS),
    secret: pick(BOOK_SECRETS),
    wonder: pick(BOOK_WONDERS),
  };
}

// Build the chat messages for one lorebook generation. `avoid` is a list of
// recent book fingerprints ("Name — core concept") the model must not reuse.
export function buildBookGenMessages(userPrompt, seed, avoid = []) {
  const idea = (userPrompt || "").trim();
  const system = (idea
    ? "You are a worldbuilder for interactive roleplay. You design lorebooks: sets of concrete " +
      "world facts a narrator draws on mid-scene. The user's CORE CONCEPT is mandatory: the setting " +
      "must BE that concept, never a different one. You NEVER reuse stock fantasy kingdoms " +
      "(Eldoria, Valoria, etc.). You avoid anything on the AVOID list. You output ONLY a single " +
      "JSON object, no prose, no code fences."
    : "You are a worldbuilder for interactive roleplay. You design lorebooks: sets of concrete " +
      "world facts a narrator draws on mid-scene. You NEVER reuse stock fantasy kingdoms " +
      "(Eldoria, Valoria, etc.) or generic lore. You always incorporate the REQUIRED elements " +
      "exactly, and you avoid anything on the AVOID list. You output ONLY a single JSON object, " +
      "no prose, no code fences.") + NAME_RULE;
  const details =
    `- Genre: ${seed.genre}.\n` +
    `- Era: ${seed.era}.\n` +
    `- Tone: ${seed.tone}.\n` +
    `- Central conflict: ${seed.conflict}.\n` +
    `- A major faction: ${seed.faction}.\n` +
    `- The heart of the setting: ${seed.location}.\n` +
    `- A local custom: ${seed.custom}.\n` +
    `- A hidden truth: ${seed.secret}.\n` +
    `- A wonder or anomaly: ${seed.wonder}.\n`;
  const required = idea
    ? `CORE CONCEPT (mandatory — the setting MUST be this):\n${idea}\n` +
      `\nFLAVOR DETAILS (random texture, NOT identity): weave in the ones that fit the core ` +
      `concept; adapt or drop any that conflicts with it. No flavor detail may change what the ` +
      `setting is — the core concept decides that.\n` +
      details
    : `REQUIRED ELEMENTS (incorporate ALL of them, naturally):\n` +
      details;
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these names or core concepts from recent lorebooks:\n` +
      avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  const userIdea = idea
    ? ""
    : `\nNo specific idea was given — invent freely around the required elements.\n`;
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "name": "a short, evocative title for this lorebook",\n` +
    `  "entries": [\n` +
    `    {\n` +
    `      "comment": "entry title (what this fact is about)",\n` +
    `      "keys": "3-6 comma-separated trigger keywords likely to appear in roleplay dialogue (names, places, terms)",\n` +
    `      "secondaryKeys": "0-3 comma-separated AND keywords, or an empty string",\n` +
    `      "content": "4-8 sentences of concrete world fact: what it is, how it works, sensory detail, and why it matters to a story; self-contained (it is injected alone)",\n` +
    `      "constant": false,\n` +
    `      "order": 100\n` +
    `    }\n` +
    `  ]\n` +
    `}\n` +
    `Rules for the entries:\n` +
    `- 10-14 entries total.\n` +
    `- Exactly 1-2 entries with "constant": true — the world overview and (optionally) the core premise; they sit in every prompt, so keep them tight and foundational. All other entries "constant": false.\n` +
    (idea
      ? `- Cover, all grounded in the core concept: the world overview; 2-3 distinct locations; the major faction plus 1-2 other groups; 2-3 notable NPCs (named, with motives); a formative historical event; local customs; the magic/technology/rules of the world; the central conflict; a hidden truth; everyday life (food, work, money, travel).\n`
      : `- Cover: the world overview; 2-3 distinct locations; the major faction plus 1-2 other groups; 2-3 notable NPCs (named, with motives); a formative historical event; the local custom; the magic/technology/rules of the world; the central conflict; the hidden truth; everyday life (food, work, money, travel).\n`) +
    `- Keys must be words characters would actually say in-scene; include proper names. Do not use the same key set for every entry.\n` +
    `- "order": lower numbers inject first; use 10-90 for foundational entries, 100 for the rest.\n` +
    `- Every entry specific and concrete; no clichés, no purple prose, no meta-commentary about roleplay.`;
  return [
    { role: "system", content: system },
    { role: "user", content: required + avoidBlock + userIdea + schema },
  ];
}

// Recover a usable book from a reply truncated mid-JSON (hit max_tokens):
// the name plus every COMPLETE entry object. String-aware brace scan so
// braces/quotes inside content don't confuse it. Null if nothing usable.
function salvageBook(s) {
  const nm = /"name"\s*:\s*"((?:[^"\\]|\\.)*)"/.exec(s);
  if (!nm) return null;
  let name;
  try { name = JSON.parse('"' + nm[1] + '"'); } catch { return null; }
  const ei = s.indexOf('"entries"');
  if (ei < 0) return null;
  const start = s.indexOf("[", ei);
  if (start < 0) return null;
  const entries = [];
  let depth = 0, objStart = -1, inStr = false, esc = false;
  for (let i = start + 1; i < s.length; i++) {
    const ch = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') { inStr = true; continue; }
    if (ch === "{") { if (depth === 0) objStart = i; depth++; }
    else if (ch === "}") {
      depth--;
      if (depth === 0 && objStart >= 0) {
        try { entries.push(JSON.parse(s.slice(objStart, i + 1))); } catch { /* incomplete */ }
        objStart = -1;
      }
    } else if (ch === "]" && depth === 0) break;
  }
  return entries.length ? { name, entries, partial: true } : null;
}

// Parse a generated lorebook. Entries come back WITHOUT ids (the caller
// assigns store uids); keys are split/trimmed, content capped, and entries
// lacking content or keys are dropped. A truncated reply is salvaged into
// its complete entries (partial: true) rather than failing outright.
export function parseGenBook(text) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  const end = s.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("No JSON object in the reply.");
  let obj;
  try { obj = JSON.parse(s.slice(start, end + 1)); }
  catch {
    try { obj = JSON.parse(sanitizeJson(s.slice(start, end + 1))); }
    catch {
      obj = salvageBook(s);
      if (!obj) throw new Error("The reply was not valid JSON.");
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const keysOf = (v, max) => String(v == null ? "" : v).split(",").map((k) => k.trim()).filter(Boolean).slice(0, max);
  const name = str(obj.name, 80);
  if (!name) throw new Error("The generated lorebook has no name.");
  const raw = Array.isArray(obj.entries) ? obj.entries : [];
  const entries = raw.slice(0, 20).map((e) => {
    const secondaryKeys = keysOf(e && e.secondaryKeys, 6);
    return {
      comment: str(e && e.comment, 200),
      keys: keysOf(e && e.keys, 12),
      secondaryKeys,
      content: str(e && e.content, 10000),
      constant: !!(e && e.constant),
      selective: secondaryKeys.length > 0,
      probability: 1,
      order: typeof (e && e.order) === "number" && isFinite(e.order) ? Math.round(e.order) : 100,
      enabled: true,
    };
  }).filter((e) => e.content && e.keys.length);
  if (!entries.length) throw new Error("The generated lorebook has no usable entries.");
  return { name, entries, partial: !!obj.partial };
}

// A short fingerprint for the book avoid-list: name + the first entry's core.
export function bookFingerprint(book) {
  const e = (book.entries && book.entries[0]) || {};
  const core = String(e.comment || e.content || "").replace(/\s+/g, " ").slice(0, 80);
  return `${book.name} — ${core}`;
}

// ---------------------------------------------------------------- scenario builder

// A scenario is a complete, ready-to-play roleplay setup built from the user's
// idea: a world (universe), an opening situation (scene + opening narration) and,
// optionally, a small cast of character BRIEFS. The briefs are then expanded into
// full characters (buildScenarioCharMessages) and the world into a detailed
// lorebook (buildScenarioBookMessages) — all grounded in the same scenario so the
// pieces stay consistent. Unlike drawSeed/drawBookSeed generation there is NO
// random mandatory seed here: the user's idea IS the seed, so the prompt steers
// toward coherence rather than forced variation.

// Build the chat messages for the scenario pass.
// opts: { charCount (0-6), wantBook (bool), personaName (string),
//         genre (string, "" = model picks), tone (string, "" = model picks),
//         worldNotes (string), wantTimeline (bool), wantFactions (bool),
//         charOpts ([{toUser, toWorld, hint}] per cast slot, "" = model picks),
//         gacha (parsed chaos-gacha cards — the mandatory rolled setup) }
export function buildScenarioMessages(userPrompt, opts = {}, avoidChars = [], avoidBooks = []) {
  const idea = (userPrompt || "").trim();
  const charCount = Math.max(0, Math.min(6, opts.charCount | 0));
  const gachaCards = Array.isArray(opts.gacha) && opts.gacha.length ? opts.gacha : null;
  const system =
    "You are a scenario designer for interactive roleplay. You build a complete, ready-to-play " +
    "scenario from the user's idea: a vivid, concrete world, an opening situation, and (when asked) " +
    "a small cast of distinct characters. You NEVER reuse stock fantasy names (Elara, Kael, Lyra, " +
    "Thorne, Seraphina, etc.) or generic settings. You avoid anything on the AVOID lists. You output " +
    "ONLY a single JSON object, no prose, no code fences." + NAME_RULE;
  const parts = [];
  parts.push(idea
    ? `The user's scenario idea (build on it faithfully): ${idea}`
    : gachaCards
      ? `No specific idea was given — the CHAOS GACHA PULL below is the seed; build the scenario from it.`
      : `No specific idea was given — invent an original, evocative scenario freely.`);
  const genre = (opts.genre || "").trim();
  const tone = (opts.tone || "").trim();
  if (genre) parts.push(`GENRE: ${genre}. The world's magic/technology, aesthetics, conflicts and everyday life must fit this genre.`);
  if (tone) parts.push(`TONE: ${tone}. Keep the world, the opening and the cast consistent with this tone.`);
  if (!genre || !tone) {
    parts.push(`Choose ${!genre && !tone ? "a genre and a tone" : !genre ? "a genre" : "a tone"} that fits the idea and report ${!genre && !tone ? "them" : "it"} in the JSON.`);
  }
  const notes = (opts.worldNotes || "").trim();
  if (notes) parts.push(`Additional world requirements from the user (honor ALL of them): ${notes}`);
  if (gachaCards) {
    parts.push(
      `CHAOS GACHA PULL — the rolled setup. These cards are MANDATORY core elements; build the whole scenario around them:\n` +
      gachaCardLines(gachaCards).join("\n") + `\n` +
      `Rules for the pull:\n` +
      `- The world IS the rolled Setting — use its genre and tone${genre || tone ? " unless an explicit GENRE/TONE is given above (the user's explicit choice wins)" : ""}.\n` +
      `- The player character HAS the rolled Power, Trait and Item — never nerf or ignore them; show at least one of them in play in the opening.\n` +
      (charCount > 0
        ? `- The rolled Companion is real and present — one cast brief must BE the companion (say so in its concept), fitting its rolled scale.\n`
        : `- The rolled Companion is real and present — introduce it in the opening narration.\n`) +
      `- The rolled Curse is an active threat that MUST drive the plot on its stated terms — never decoration.\n` +
      `- The rarer the card, the bigger its role in the world's conflicts. Keep every card usable in the SAME story.`
    );
  }
  if (charCount > 0) {
    parts.push(
      `INTRODUCE EXACTLY ${charCount} CHARACTER${charCount === 1 ? "" : "S"}: distinct named people who fit ` +
      `this world and the opening scene. Each needs a clear role and a hook that brings them into contact ` +
      `with the user. The FIRST character is the primary one the user meets first; make them the most ` +
      `developed. Do not duplicate roles or core concepts between them.`
    );
    const charOpts = Array.isArray(opts.charOpts) ? opts.charOpts : [];
    const slotLines = [];
    for (let i = 0; i < charCount; i++) {
      const o = charOpts[i] || {};
      const bits = [];
      if (o.toUser) bits.push(`relationship to the user: ${o.toUser}`);
      if (o.toWorld) bits.push(`place in the world: ${o.toWorld}`);
      if (o.hint) bits.push(`the user's hint for them: ${o.hint}`);
      if (bits.length) slotLines.push(`- Character ${i + 1}${i === 0 ? " (the primary)" : ""}: ${bits.join("; ")}.`);
    }
    if (slotLines.length) {
      parts.push(`PER-CHARACTER REQUIREMENTS (honor each slot; report the relationships in the briefs):\n` + slotLines.join("\n"));
    }
  } else {
    parts.push(`Introduce NO characters — return an empty "characters" array. The narrator runs the world alone.`);
  }
  if (opts.wantBook) {
    parts.push(
      `A detailed lorebook will be generated separately FROM this world — make the universe rich and ` +
      `concrete enough to support 10-14 world facts (places, factions, history, rules, customs, secrets).`
    );
  }
  if (opts.wantTimeline || opts.wantFactions) {
    const bits = [];
    if (opts.wantTimeline) bits.push("a timeline of 5-8 historical events leading up to the opening");
    if (opts.wantFactions) bits.push("3-5 factions competing for power or influence");
    parts.push(
      `A world-detail pass will generate ${bits.join(" and ")} FROM this world — give the universe a deep ` +
      `history (a formative event or era that still shapes the present) and concrete power groups with ` +
      `competing goals, so the timeline and factions have real material to build on.`
    );
  }
  if (opts.personaName) {
    parts.push(`The user plays ${opts.personaName}. Never write dialogue, thoughts or actions for ${opts.personaName}.`);
  }
  const avoidCharBlock = avoidChars.length
    ? `\nAVOID — do NOT reuse these names or core concepts from existing characters:\n` +
      avoidChars.map((a) => `- ${a}`).join("\n")
    : "";
  const avoidBookBlock = avoidBooks.length
    ? `\nAVOID — do NOT reuse these names or core concepts from existing lorebooks/worlds:\n` +
      avoidBooks.map((a) => `- ${a}`).join("\n")
    : "";
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "title": "a short, evocative title for the chat (under 60 characters)",\n` +
    `  "genre": "the genre label — the one given above, or your chosen one if none was given",\n` +
    `  "tone": "the tone label — the one given above, or your chosen one if none was given",\n` +
    `  "universe": "6-10 sentences: the world — era, tone, place, how it works, its rules/magic/technology, the central tension; concrete and specific, enough to ground a detailed lorebook",\n` +
    `  "scene": "4-8 sentences: the OPENING situation — where the user is right now, the time, atmosphere, sensory detail, what is happening and the hook that draws them in",\n` +
    `  "opening": "120-250 words of in-world opening narration that sets the scene and ends at a natural point for the user to act or speak; third person; never speak, act or decide for the user; NPC dialogue may appear formatted **Name**: \\"...\\"",\n` +
    `  "characters": [\n` +
    `    {"name": "a unique, plausible, pronounceable personal name (real-world style, any culture; not a stock fantasy name, never a random letter string)", "role": "who they are in one line", "toUser": "their relationship to the user — the one required for this slot, or your choice if none was given", "toWorld": "their place in the world's power structure — the one required for this slot, or your choice if none was given", "concept": "2-4 sentences: who they are, what they want, and how they connect to the user and the opening scene"}\n` +
    `  ]\n` +
    `}\n` +
    `Rules:\n` +
    `- "characters" must hold EXACTLY ${charCount} entr${charCount === 1 ? "y" : "ies"}${charCount === 0 ? " (an empty array)" : ""}.\n` +
    `- Every field specific and concrete; no clichés, no purple prose, no meta-commentary about roleplay.\n` +
    `- The universe, scene, opening and characters must all be consistent with each other.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + avoidCharBlock + avoidBookBlock + schema },
  ];
}

// Walk a truncated reply's `"key": [ {...}, {...` array and recover every
// COMPLETE top-level object (string-aware brace matching). Shared by the
// scenario and world-detail salvage paths.
function salvageObjectArray(s, key) {
  const out = [];
  const ci = s.indexOf(`"${key}"`);
  if (ci < 0) return out;
  const start = s.indexOf("[", ci);
  if (start < 0) return out;
  let depth = 0, objStart = -1, inStr = false, esc = false;
  for (let i = start + 1; i < s.length; i++) {
    const ch = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') { inStr = true; continue; }
    if (ch === "{") { if (depth === 0) objStart = i; depth++; }
    else if (ch === "}") {
      depth--;
      if (depth === 0 && objStart >= 0) {
        try { out.push(JSON.parse(s.slice(objStart, i + 1))); } catch { /* incomplete */ }
        objStart = -1;
      }
    } else if (ch === "]" && depth === 0) break;
  }
  return out;
}

// Recover a usable scenario from a reply truncated mid-JSON: the top-level
// string fields plus every COMPLETE character brief object. Null if no universe.
function salvageScenario(s) {
  const field = (key) => {
    const m = new RegExp(`"${key}"\\s*:\\s*"((?:[^"\\\\]|\\\\.)*)"`).exec(s);
    if (!m) return "";
    try { return JSON.parse('"' + m[1] + '"'); } catch { return ""; }
  };
  const universe = field("universe");
  if (!universe) return null;
  return {
    title: field("title"), genre: field("genre"), tone: field("tone"),
    universe, scene: field("scene"), opening: field("opening"),
    characters: salvageObjectArray(s, "characters"), partial: true,
  };
}

// Parse the scenario pass. `charCount` is the requested cast size (0 = none).
// A truncated reply is salvaged into its complete fields/briefs (partial: true).
export function parseScenario(text, charCount = 0) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    try { obj = JSON.parse(sanitizeJson(cand)); }
    catch {
      obj = salvageScenario(s);
      if (!obj) throw new Error("The reply was not valid JSON.");
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const want = Math.max(0, Math.min(6, charCount | 0));
  const universe = str(obj.universe, 20000);
  if (!universe) throw new Error("The generated scenario has no universe.");
  const title = str(obj.title, 100) || "New scenario";
  const genre = str(obj.genre, 100);
  const tone = str(obj.tone, 200);
  const scene = str(obj.scene, 10000);
  const opening = str(obj.opening, 20000);
  const raw = Array.isArray(obj.characters) ? obj.characters : [];
  const characters = want > 0
    ? raw.slice(0, want).map((c) => ({
        name: str(c && c.name, 80),
        role: str(c && c.role, 300),
        toUser: str(c && c.toUser, 200),
        toWorld: str(c && c.toWorld, 300),
        concept: str(c && c.concept, 2000),
      })).filter((c) => c.name)
    : [];
  if (want > 0 && !characters.length) throw new Error("The generated scenario has no character briefs.");
  if (want === 0 && !opening) throw new Error("The generated scenario has no opening narration.");
  return { title, genre, tone, universe, scene, opening, characters, partial: !!obj.partial };
}

// Build the chat messages for the scenario's world-detail pass: a timeline of
// the history that led to the opening, and the factions competing inside the
// world. Grounded in the scenario (no random seed); the caller attaches the
// parsed result to scenario.world so the lorebook and character passes stay
// consistent with it.
// opts: { wantTimeline (bool), wantFactions (bool) }
export function buildScenarioWorldMessages(scenario, userPrompt, opts = {}, avoid = []) {
  const wantTimeline = !!opts.wantTimeline;
  const wantFactions = !!opts.wantFactions;
  const idea = (userPrompt || "").trim();
  const system =
    "You are a worldbuilder for interactive roleplay. You deepen an ALREADY-DEFINED scenario with its " +
    "history and power structure: a timeline of events that led to the opening, and the factions that " +
    "compete inside the world. Stay faithful to the given world — never invent a different setting or " +
    "contradict it. You avoid anything on the AVOID list. You output ONLY a single JSON object, no prose, " +
    "no code fences." + NAME_RULE;
  const parts = [`SCENARIO TITLE: ${scenario.title}`];
  if (scenario.genre) parts.push(`GENRE: ${scenario.genre}`);
  if (scenario.tone) parts.push(`TONE: ${scenario.tone}`);
  parts.push(`WORLD / UNIVERSE (stay faithful to this):\n${scenario.universe}`);
  if (scenario.scene) parts.push(`OPENING SCENE: ${scenario.scene}`);
  if (scenario.characters && scenario.characters.length) {
    parts.push(`CAST (name — role): ${scenario.characters.map((c) => `${c.name} — ${c.role}`).join("; ")}.`);
  }
  if (idea) parts.push(`The user's original idea: ${idea}`);
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these names or core concepts from recent lorebooks:\n` +
      avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  const timelineSchema = wantTimeline
    ? `  "timeline": [\n` +
      `    {"when": "a relative date label, e.g. '~300 years before the opening', 'Last spring', 'Three weeks ago'", "event": "1-2 sentences: what happened, concrete and specific", "impact": "1 sentence: how it still shapes the present day"}\n` +
      `  ],\n`
    : `  "timeline": [],\n`;
  const factionsSchema = wantFactions
    ? `  "factions": [\n` +
      `    {\n` +
      `      "name": "a unique, evocative group name (not a stock fantasy name)",\n` +
      `      "kind": "what kind of group: guild, corporation, cult, government, criminal syndicate, noble house, rebel cell, order — whatever fits the world",\n` +
      `      "goal": "1-2 sentences: what they want and why",\n` +
      `      "methods": "1 sentence: how they pursue it (trade, violence, secrets, law, faith…)",\n` +
      `      "leader": "a named person with a plausible, pronounceable name (a cast member only if it fits their role)",\n` +
      `      "relations": "1-2 sentences: their stance toward at least one other faction, and where the user could slot in",\n` +
      `      "secret": "1 sentence: a hidden truth about them that can surface through play"\n` +
      `    }\n` +
      `  ]\n`
    : `  "factions": []\n`;
  const rules = [];
  if (wantTimeline) {
    rules.push(
      `- "timeline": 5-8 events, ordered OLDEST to MOST RECENT. Span the world's history: a formative era, ` +
      `a turning point, living memory. The most recent event must lead directly into the opening scene. ` +
      `No two events with the same shape; every "impact" must matter to a story happening NOW.`
    );
  } else {
    rules.push(`- "timeline" must be an empty array.`);
  }
  if (wantFactions) {
    rules.push(
      `- "factions": 3-5 distinct groups with different kinds, goals and methods — no two factions with the ` +
      `same core concept. Tie at least one faction to a cast member (as member, leader or opponent) where it ` +
      `fits their role. Every faction must have a concrete stake in the world's central tension.`
    );
  } else {
    rules.push(`- "factions" must be an empty array.`);
  }
  rules.push(`- Everything specific and concrete; no clichés, no purple prose, no meta-commentary about roleplay.`);
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` + timelineSchema + factionsSchema + `}\n` +
    `Rules:\n` + rules.join("\n");
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + avoidBlock + schema },
  ];
}

// Parse the world-detail pass. Requested categories must yield at least one
// usable item; a truncated reply is salvaged into its complete objects
// (partial: true). Unrequested categories come back empty.
export function parseScenarioWorld(text, opts = {}) {
  const wantTimeline = !!opts.wantTimeline;
  const wantFactions = !!opts.wantFactions;
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    try { obj = JSON.parse(sanitizeJson(cand)); }
    catch {
      obj = {
        timeline: salvageObjectArray(s, "timeline"),
        factions: salvageObjectArray(s, "factions"),
        partial: true,
      };
      if (!obj.timeline.length && !obj.factions.length) throw new Error("The reply was not valid JSON.");
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const timeline = (Array.isArray(obj.timeline) ? obj.timeline : []).slice(0, 12).map((t) => ({
    when: str(t && t.when, 200),
    event: str(t && t.event, 2000),
    impact: str(t && t.impact, 1000),
  })).filter((t) => t.event);
  const factions = (Array.isArray(obj.factions) ? obj.factions : []).slice(0, 8).map((f) => ({
    name: str(f && f.name, 80),
    kind: str(f && f.kind, 100),
    goal: str(f && f.goal, 1500),
    methods: str(f && f.methods, 1000),
    leader: str(f && f.leader, 200),
    relations: str(f && f.relations, 1500),
    secret: str(f && f.secret, 1000),
  })).filter((f) => f.name);
  if (wantTimeline && !timeline.length) throw new Error("The generated world has no timeline events.");
  if (wantFactions && !factions.length) throw new Error("The generated world has no factions.");
  return {
    timeline: wantTimeline ? timeline : [],
    factions: wantFactions ? factions : [],
    partial: !!obj.partial,
  };
}

// Build the chat messages for the scenario's optional point-buy CYOA pass —
// the forum-CYOA format (Worm CYOA et al.): a premise, mutually exclusive
// ORIGINS (how the player enters the world, each with a victory condition),
// DIFFICULTY tiers that set a limited POINT BUDGET, POWERS and PERKS that cost
// points, and COMPLICATIONS that GRANT points (drawbacks/plot hooks, some
// origin-gated, some repeatable). Generic — themed to THIS world's genre and
// rules, never assumed to be superheroes/Worm. opts: { personaName (string),
// gacha (parsed chaos-gacha cards — the sheet grounds in the rolled setup) }
export function buildScenarioCyoaMessages(scenario, userPrompt, opts = {}) {
  const idea = (userPrompt || "").trim();
  const system =
    "You are a CYOA designer for interactive roleplay. You build a POINT-BUY setup sheet for an " +
    "ALREADY-DEFINED scenario: the player picks an origin, a difficulty (which sets their point " +
    "budget), then spends points on powers and perks, and may take complications (drawbacks that " +
    "grant extra points and drive the plot). The format is a GENERIC point-buy CYOA — do NOT assume " +
    "any specific franchise (e.g. Worm/superheroes); theme every option to THIS world. Stay faithful " +
    "to the given world — every option must fit its genre, rules and tone. You output ONLY a single " +
    "JSON object, no prose, no code fences." + NAME_RULE;
  const parts = [`SCENARIO TITLE: ${scenario.title}`];
  if (scenario.genre) parts.push(`GENRE: ${scenario.genre}`);
  if (scenario.tone) parts.push(`TONE: ${scenario.tone}`);
  parts.push(`WORLD / UNIVERSE (stay faithful to this):\n${scenario.universe}`);
  if (scenario.scene) parts.push(`OPENING SCENE: ${scenario.scene}`);
  if (scenario.characters && scenario.characters.length) {
    parts.push(`CAST (name — role): ${scenario.characters.map((c) => `${c.name} — ${c.role}`).join("; ")}.`);
  }
  const w = scenario.world || null;
  if (w && w.factions && w.factions.length) {
    parts.push(`FACTIONS (complications should pull on their conflicts):\n` + w.factions.map((f) => `- ${f.name} (${f.kind}): ${f.goal}`).join("\n"));
  }
  if (w && w.timeline && w.timeline.length) {
    parts.push(`WORLD TIMELINE (history the setup can draw on):\n` +
      w.timeline.map((t) => `- ${t.when}: ${t.event}`).join("\n"));
  }
  const gachaCards = Array.isArray(opts.gacha) && opts.gacha.length ? opts.gacha : null;
  if (gachaCards) {
    parts.push(
      `CHAOS GACHA PULL (the player's rolled setup — ground the sheet in it):\n` +
      gachaCardLines(gachaCards).join("\n") + `\n` +
      `- The powers list MUST include the rolled Power (adapted to this world, cost 2); the perks MUST include the rolled Trait and the rolled Item (cost 1 each).\n` +
      `- The complications MUST include the rolled Curse as a concrete plot hook (grant points scaled to its severity).\n` +
      `- Flavor the premise and origins around the rolled Setting and Companion. The point-buy rules below still apply.`
    );
  }
  if (idea) parts.push(`The user's original idea: ${idea}`);
  if (opts.personaName) {
    parts.push(`The player character is ${opts.personaName}. The powers/perks belong to them; never write their dialogue, thoughts or actions for them.`);
  }
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "premise": "2-4 sentences: the setup — how the player comes into this world, what is at stake, and the one rule they must remember (e.g. conflict is inevitable)",\n` +
    `  "origins": [\n` +
    `    {"name": "a short origin name", "description": "3-5 sentences: how the player enters the world as this origin — what they are, what they keep/control, what is restricted or different for them", "victory": "1-2 sentences: this origin's win condition — what lets them 'win' or go home"}\n` +
    `  ],\n` +
    `  "difficulties": [\n` +
    `    {"name": "a short tier name", "points": 6, "description": "1-2 sentences: how dangerous the world is at this tier and any modifier (e.g. powers start stronger/weaker)"}\n` +
    `  ],\n` +
    `  "powers": [\n` +
    `    {"name": "a short power name", "cost": 2, "description": "2-4 sentences: a significant ability that fits this world's magic/technology — what it does, its scale, its limits, how it can grow"}\n` +
    `  ],\n` +
    `  "perks": [\n` +
    `    {"name": "a short perk name", "cost": 1, "description": "1-3 sentences: a minor advantage, resource, skill or protection", "origin": "an origin name this perk is restricted to, or \\"\\" for any origin"}\n` +
    `  ],\n` +
    `  "complications": [\n` +
    `    {"name": "a short complication name", "points": 2, "description": "2-3 sentences: a drawback or threat that GRANTS points — a concrete plot hook with timing (who comes for the player, what goes wrong, what is owed)", "origin": "an origin name this is restricted to, or \\"\\" for any", "max": 1}\n` +
    `  ]\n` +
    `}\n` +
    `Rules:\n` +
    `- 2-4 origins, mutually exclusive, genuinely different ways into the world (e.g. dropped-in outsider, reborn native, transformed being, established local). Each restricts or enables different options.\n` +
    `- 3-5 difficulty tiers with DIFFERENT point budgets from 0 to 12 (e.g. 12 / 9 / 6 / 3 / 0). The 0-point tier (if present) must say the player MUST take complications to earn any points, and powers start weaker.\n` +
    `- 6-10 powers, cost 2 each, buyable multiple times only if the description says so. Distinct domains — no two powers that do the same thing. Fit the world's rules; scale them to the genre.\n` +
    `- 8-12 perks, cost 1 each, bought once unless stated. At least 2 perks restricted to a specific origin.\n` +
    `- 6-10 complications granting 1-4 points each. At least 2 restricted to a specific origin; 1-2 repeatable ("max": 2-3, e.g. one per faction/enemy). Every complication is a concrete story hook with a stated schedule, not a vague penalty.\n` +
    `- Everything grounded in the world, its factions and cast; name real threats from the setting. No clichés, no purple prose, no meta-commentary about roleplay, no stock fantasy names.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Parse the point-buy sheet. Requires at least one origin, one difficulty and
// one power; a truncated reply is salvaged into its complete objects
// (partial: true). Costs/points are clamped to sane integers.
export function parseScenarioCyoa(text) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj;
  let salvaged = false;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    try { obj = JSON.parse(sanitizeJson(cand)); }
    catch {
      salvaged = true;
      obj = {
        premise: "",
        origins: salvageObjectArray(s, "origins"),
        difficulties: salvageObjectArray(s, "difficulties"),
        powers: salvageObjectArray(s, "powers"),
        perks: salvageObjectArray(s, "perks"),
        complications: salvageObjectArray(s, "complications"),
        partial: true,
      };
      if (!obj.origins.length && !obj.difficulties.length && !obj.powers.length &&
          !obj.perks.length && !obj.complications.length) {
        throw new Error("The reply was not valid JSON.");
      }
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const int = (v, lo, hi, dflt) => {
    const n = typeof v === "number" && isFinite(v) ? Math.round(v) : dflt;
    return Math.max(lo, Math.min(hi, n));
  };
  const premise = str(obj.premise, 2000);
  const origins = (Array.isArray(obj.origins) ? obj.origins : []).slice(0, 6).map((o) => ({
    name: str(o && o.name, 100),
    description: str(o && o.description, 3000),
    victory: str(o && o.victory, 800),
  })).filter((o) => o.name && o.description);
  const difficulties = (Array.isArray(obj.difficulties) ? obj.difficulties : []).slice(0, 8).map((d) => ({
    name: str(d && d.name, 100),
    points: int(d && d.points, 0, 20, 6),
    description: str(d && d.description, 1000),
  })).filter((d) => d.name);
  const powers = (Array.isArray(obj.powers) ? obj.powers : []).slice(0, 16).map((p) => ({
    name: str(p && p.name, 100),
    cost: int(p && p.cost, 1, 4, 2),
    description: str(p && p.description, 3000),
  })).filter((p) => p.name && p.description);
  const perks = (Array.isArray(obj.perks) ? obj.perks : []).slice(0, 20).map((p) => ({
    name: str(p && p.name, 100),
    cost: int(p && p.cost, 1, 3, 1),
    description: str(p && p.description, 2000),
    origin: str(p && p.origin, 100),
  })).filter((p) => p.name && p.description);
  const complications = (Array.isArray(obj.complications) ? obj.complications : []).slice(0, 16).map((c) => ({
    name: str(c && c.name, 100),
    points: int(c && c.points, 1, 6, 2),
    description: str(c && c.description, 2000),
    origin: str(c && c.origin, 100),
    max: int(c && c.max, 1, 3, 1),
  })).filter((c) => c.name && c.description);
  if (!origins.length) throw new Error("The generated CYOA has no origins.");
  // A truncated reply may lose the later arrays; keep what salvaged (partial).
  if (!salvaged) {
    if (!difficulties.length) throw new Error("The generated CYOA has no difficulty tiers.");
    if (!powers.length) throw new Error("The generated CYOA has no powers.");
  }
  return { premise, origins, difficulties, powers, perks, complications, partial: !!obj.partial };
}

// Point math for a pick set. picks: { origin, difficulty, powers:[names],
// perks:[names], complications:[{name, times}] }. Matching is case-insensitive;
// unknown names contribute nothing. Budget = difficulty points + complication
// grants; spent = power + perk costs. Pure — the UI enforces gates/caps.
export function cyoaTotals(sheet, picks) {
  const pk = picks || {};
  const find = (arr, name) => (arr || []).find((x) => x.name.toLowerCase() === String(name || "").toLowerCase());
  const diff = find(sheet.difficulties, pk.difficulty);
  let budget = diff ? diff.points : 0;
  for (const c of pk.complications || []) {
    const def = find(sheet.complications, c.name);
    if (def) budget += def.points * Math.max(1, Math.min(def.max || 1, c.times || 1));
  }
  let spent = 0;
  for (const name of pk.powers || []) { const p = find(sheet.powers, name); if (p) spent += p.cost; }
  for (const name of pk.perks || []) { const p = find(sheet.perks, name); if (p) spent += p.cost; }
  return { budget, spent, left: budget - spent };
}

// ---------------------------------------------------------------- chaos gacha

// Rarity ladder for the Chaos Gacha (Scenario Builder option). Weights sum to
// 100 — higher tiers are exponentially rarer and MUST be written at the
// matching power level. Curse rolls use the same ladder as SEVERITY (a Divine
// curse is campaign-ending stakes, not a stubbed toe).
export const GACHA_TIERS = [
  { name: "Common", color: "#aed1d1", weight: 30, level: "mundane, everyday usefulness — a handy trick or tool, nothing world-shaking" },
  { name: "Uncommon", color: "#7ec850", weight: 24, level: "notably useful — a real edge over ordinary people, but limited in scale" },
  { name: "Rare", color: "#4aa3ff", weight: 18, level: "remarkable — stands out in a city, bends the rules a little" },
  { name: "Elite", color: "#b07cff", weight: 12, level: "powerful — a serious force, feared or coveted by factions" },
  { name: "Epic", color: "#ff5cf0", weight: 8, level: "extraordinary — reshapes a region or a life, draws powerful attention" },
  { name: "Transcendent", color: "#ff9d42", weight: 4.5, level: "legend-in-the-making — breaks known limits, warps reality around it" },
  { name: "Legendary", color: "#ffd75e", weight: 2.5, level: "mythic — the stuff of songs, moves nations, costs something dear" },
  { name: "Mythical", color: "#ff5e5e", weight: 0.8, level: "world-shaking — bends the setting's fundamental rules" },
  { name: "Divine", color: "#ffffff", weight: 0.2, level: "cosmic — godlike scale, reality itself is the limit; handle with awe" },
];

// The six card slots of one pull. kind drives Advantage semantics: boons and
// the world keep the HIGHER of two rolls, curses keep the MILDER (lower).
export const GACHA_SLOTS = [
  { key: "setting", label: "Setting", icon: "🌍", kind: "world" },
  { key: "power", label: "Power", icon: "⚡", kind: "boon" },
  { key: "trait", label: "Trait", icon: "🧬", kind: "boon" },
  { key: "item", label: "Item", icon: "🗡️", kind: "boon" },
  { key: "companion", label: "Companion", icon: "🐾", kind: "boon" },
  { key: "curse", label: "Curse", icon: "💀", kind: "curse" },
];

// Weighted rarity draw. `rng` is injectable for tests (default Math.random).
// Advantage draws twice and keeps the better roll FOR THE PLAYER.
export function rollGachaTier(rng = Math.random, advantage = false, kind = "boon") {
  const total = GACHA_TIERS.reduce((s, t) => s + t.weight, 0);
  const draw = () => {
    let r = rng() * total;
    for (let i = 0; i < GACHA_TIERS.length; i++) {
      r -= GACHA_TIERS[i].weight;
      if (r < 0) return i;
    }
    return GACHA_TIERS.length - 1;
  };
  const a = draw();
  if (!advantage) return a;
  const b = draw();
  return kind === "curse" ? Math.min(a, b) : Math.max(a, b);
}

// One full pull's client-side rarity rolls (the card content is generated
// separately at these tiers — the client owns the odds, the model the prose).
export function rollGachaTiers(opts = {}) {
  const rng = opts.rng || Math.random;
  const adv = !!opts.advantage;
  return GACHA_SLOTS.map((s) => ({ slot: s.key, tier: rollGachaTier(rng, adv, s.kind) }));
}

// Prompt lines for a parsed pull — shared by the scenario/CYOA passes and
// the system-prompt injection.
export function gachaCardLines(cards) {
  return (cards || []).map((c) => {
    const t = GACHA_TIERS[c.tier] || GACHA_TIERS[0];
    const slot = GACHA_SLOTS.find((s) => s.key === c.slot);
    const label = slot ? slot.label : c.slot;
    const extra = c.slot === "setting" && (c.genre || c.tone) ? ` [${[c.genre, c.tone].filter(Boolean).join(" · ")}]` : "";
    return `- ${label} (${c.slot === "curse" ? "severity" : "rarity"}: ${t.name})${extra} — ${c.name}: ${c.description}`;
  });
}

const GACHA_NAME_DESC = {
  setting: "a short, evocative setting name",
  power: "a short power name",
  trait: "a short trait name",
  item: "a short item name",
  companion: "a plausible, pronounceable name",
  curse: "a short curse name",
};
const GACHA_CARD_DESC = {
  setting: "3-5 sentences: the world the story happens in — era, place, how it works, its central tension; at the rolled rarity's scale",
  power: "2-4 sentences: an ability the player character HAS — what it does, its scale, its limits, how it can grow; at the rolled rarity's power level",
  trait: "1-3 sentences: an innate talent, mark or quirk the player character HAS — at the rolled rarity's scale",
  item: "2-4 sentences: a signature object the player character carries — what it does, its history, its price or limits; at the rolled rarity's scale",
  companion: "2-4 sentences: a creature, construct or person bound to the player — what it is, what it can do, its personality and the bond; at the rolled rarity's scale",
  curse: "2-3 sentences: a concrete drawback or threat hanging over the player — a plot hook with timing (who comes for them, what goes wrong, what is owed); at the rolled SEVERITY's scale",
};
function gachaSlotSchema(key) {
  const extra = key === "setting" ? `"genre": "the genre label", "tone": "the tone label", ` : "";
  return `{"name": "${GACHA_NAME_DESC[key]}", ${extra}"description": "${GACHA_CARD_DESC[key]}"}`;
}

const GACHA_SYSTEM =
  "You are the CHAOS GACHA — a random-draw engine that deals the setup for an interactive roleplay " +
  "scenario. Each card's rarity was already rolled by the client; you write its content at EXACTLY " +
  "that tier's power level. The cards are a chaotic mix — boons and a curse — and the player builds " +
  "a story from whatever they pulled. Be GENERIC: do NOT assume any specific franchise. Every card " +
  "must be usable in the SAME story. You output ONLY a single JSON object, no prose, no code fences." +
  NAME_RULE;

// Build the full-pull generation pass. `rolls` is the client-side tier set
// from rollGachaTiers; opts: { idea, genre, tone, personaName }.
export function buildGachaMessages(rolls, opts = {}) {
  const rollList = (rolls || []).map((r) => {
    const slot = GACHA_SLOTS.find((s) => s.key === r.slot);
    const t = GACHA_TIERS[r.tier] || GACHA_TIERS[0];
    if (!slot) return "";
    return `- ${slot.label} (${slot.key}) — ${slot.kind === "curse" ? "SEVERITY" : "rarity"} ${t.name}: ${t.level}`;
  }).filter(Boolean);
  const parts = [`THE ROLLED CARDS (write each at its rolled tier's level — no upgrading, no downgrading):\n` + rollList.join("\n")];
  const idea = (opts.idea || "").trim();
  if (idea) parts.push(`The user's extra direction (weave it in; the rolled cards stay mandatory): ${idea}`);
  const genre = (opts.genre || "").trim();
  const tone = (opts.tone || "").trim();
  if (genre) parts.push(`The user requires GENRE: ${genre} — the Setting card must fit it.`);
  if (tone) parts.push(`The user requires TONE: ${tone} — the Setting card must fit it.`);
  if (opts.personaName) {
    parts.push(`The player character is ${opts.personaName}. The Power/Trait/Item belong to them, the Companion is bound to them, the Curse hangs over them. Never write their dialogue, thoughts or actions.`);
  }
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n{\n` +
    GACHA_SLOTS.map((sl) => `  "${sl.key}": ${gachaSlotSchema(sl.key)}`).join(",\n") +
    `\n}\n` +
    `Rules:\n` +
    `- Match each card to its rolled tier's level exactly — a Common power is a handy trick, a Divine power is cosmic; a Common curse is an inconvenience, a Divine curse is apocalyptic.\n` +
    `- The cards must work together in ONE story even when they clash — the clash IS the hook.\n` +
    `- The curse is a real, active threat with concrete stakes and timing, never a vague penalty.\n` +
    `- Every card specific and concrete; no clichés, no purple prose, no meta-commentary about roleplay, no stock fantasy names.`;
  return [
    { role: "system", content: GACHA_SYSTEM },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Recover one COMPLETE slot object from a truncated reply (string-aware
// brace scan from the slot's key). Null when absent or incomplete.
function salvageSlotObject(s, key) {
  const ci = s.indexOf(`"${key}"`);
  if (ci < 0) return null;
  const start = s.indexOf("{", ci);
  if (start < 0) return null;
  let depth = 0, inStr = false, esc = false;
  for (let i = start; i < s.length; i++) {
    const ch = s[i];
    if (inStr) {
      if (esc) esc = false;
      else if (ch === "\\") esc = true;
      else if (ch === '"') inStr = false;
      continue;
    }
    if (ch === '"') inStr = true;
    else if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth === 0) {
        try { return JSON.parse(s.slice(start, i + 1)); } catch { return null; }
      }
    }
  }
  return null;
}

// Parse the full pull. The client-rolled tiers ALWAYS win over model drift.
// Requires the Setting and Power cards; a truncated reply keeps every complete
// card (partial: true). Returns { cards, partial }.
export function parseGacha(text, rolls) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj;
  let salvaged = false;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    try { obj = JSON.parse(sanitizeJson(cand)); }
    catch {
      salvaged = true;
      obj = {};
      for (const sl of GACHA_SLOTS) {
        const o = salvageSlotObject(s, sl.key);
        if (o) obj[sl.key] = o;
      }
      if (!Object.keys(obj).length) throw new Error("The reply was not valid JSON.");
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const tierOf = (slotKey) => {
    const r = (rolls || []).find((x) => x.slot === slotKey);
    return Math.max(0, Math.min(GACHA_TIERS.length - 1, (r ? r.tier : 0) | 0));
  };
  const cards = [];
  for (const sl of GACHA_SLOTS) {
    const o = obj[sl.key];
    if (!o || typeof o !== "object") continue;
    const name = str(o.name, 100);
    const description = str(o.description, 3000);
    if (!name || !description) continue;
    const card = { slot: sl.key, name, tier: tierOf(sl.key), description };
    if (sl.key === "setting") { card.genre = str(o.genre, 100); card.tone = str(o.tone, 200); }
    cards.push(card);
  }
  const has = (k) => cards.some((c) => c.slot === k);
  if (!has("setting") || !has("power")) throw new Error("The gacha pull is missing its Setting or Power card.");
  return { cards, partial: salvaged || cards.length < GACHA_SLOTS.length };
}

// Build a single-card reroll pass: one slot at its freshly rolled tier, the
// other cards as context. `rolls` carries the NEW tier for slotKey.
export function buildGachaRerollMessages(slotKey, rolls, cards, opts = {}) {
  const slot = GACHA_SLOTS.find((s) => s.key === slotKey);
  if (!slot) throw new Error("Unknown gacha slot: " + slotKey);
  const r = (rolls || []).find((x) => x.slot === slotKey);
  const tier = GACHA_TIERS[Math.max(0, Math.min(GACHA_TIERS.length - 1, (r ? r.tier : 0) | 0))];
  const parts = [
    `REROLL ONE CARD: ${slot.label} (${slot.key}) — ${slot.kind === "curse" ? "SEVERITY" : "rarity"} ${tier.name}: ${tier.level}. Write the new card at EXACTLY this tier's level.`,
  ];
  const others = (cards || []).filter((c) => c.slot !== slotKey);
  if (others.length) {
    parts.push(`THE OTHER CARDS (context — the new card must be usable in the same story${slotKey === "setting" ? "" : "; the Setting stays as it is"}):\n` + gachaCardLines(others).join("\n"));
  }
  const idea = (opts.idea || "").trim();
  if (idea) parts.push(`The user's extra direction: ${idea}`);
  const schema =
    `\nReturn ONLY a JSON object — the new ${slot.label} card:\n` + gachaSlotSchema(slotKey) +
    `\nRules: match the rolled tier's level exactly; specific and concrete; no clichés, no purple prose, no franchise assumptions, no stock fantasy names.`;
  return [
    { role: "system", content: GACHA_SYSTEM },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Parse one rerolled card; `tier` is the client roll and always wins.
export function parseGachaCard(text, slotKey, tier) {
  if (!GACHA_SLOTS.some((s) => s.key === slotKey)) throw new Error("Unknown gacha slot: " + slotKey);
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    try { obj = JSON.parse(sanitizeJson(cand)); }
    catch {
      const o = salvageSlotObject(s, slotKey);
      if (o) obj = o;
      else {
        const field = (key) => {
          const m = new RegExp(`"${key}"\\s*:\\s*"((?:[^"\\\\]|\\\\.)*)"`).exec(s);
          if (!m) return "";
          try { return JSON.parse('"' + m[1] + '"'); } catch { return ""; }
        };
        obj = { name: field("name"), description: field("description"), genre: field("genre"), tone: field("tone") };
      }
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const name = str(obj.name, 100);
  const description = str(obj.description, 3000);
  if (!name || !description) throw new Error("The re-rolled card has no name or description.");
  const card = {
    slot: slotKey, name, description,
    tier: Math.max(0, Math.min(GACHA_TIERS.length - 1, tier | 0)),
  };
  if (slotKey === "setting") { card.genre = str(obj.genre, 100); card.tone = str(obj.tone, 200); }
  return card;
}

// ---------------------------------------------------------------- RPG mode

// Default RPG sheet for a chat: standard pools (Health, Mana) + counters
// (Gold, XP). Everything is editable — names, kinds, extra stats (Stamina,
// Sanity, Reputation…), currency rename. `uid` is the caller's id factory.
export function defaultRpg(uid) {
  return {
    enabled: true,
    stats: [
      { id: uid(), name: "Health", kind: "pool", cur: 100, max: 100,
        meaning: "Physical condition. Above 75%: unhindered. 40-75%: wounded — pain, slowed, bleeding. 15-40%: badly wounded — desperate, fading stamina. Below 15%: critical — collapse risk, every exertion dangerous. 0: downed and dying; narrate incapacitation, death only if the story earns it." },
      { id: uid(), name: "Mana", kind: "pool", cur: 50, max: 50,
        meaning: "Magical energy. Spells cost mana (minor ~5, standard 10-20, major 30+). Below 20%: casting visibly strains. 0: no casting until it recovers." },
      { id: uid(), name: "Gold", kind: "counter", cur: 0, max: 0,
        meaning: "Money. Purchases must be affordable at world-appropriate prices; 0 means broke (debt is possible). Spending and income move it." },
      { id: uid(), name: "XP", kind: "counter", cur: 0, max: 0,
        meaning: "Experience gained by overcoming challenges. Every 100 XP is a growth milestone — narrate a new capability, reputation or rank." },
    ],
    quests: [], inventory: [], npcs: [], log: [],
  };
}

// The post-reply bookkeeping pass: read the latest exchange, report ONLY the
// stat/quest/inventory/NPC changes it justifies. ctx: { stats, quests,
// inventory, npcs, universe, transcript, personaName }.
export function buildRpgUpdateMessages(ctx) {
  const system =
    "You are the game engine of an interactive RPG roleplay. After each exchange you update the " +
    "player's sheet: stats, quests, inventory and NPC dispositions. You report ONLY changes justified " +
    "by what actually happened in the latest exchange — never invent events, never change anything " +
    "the scene does not support. You output ONLY a single JSON object, no prose, no code fences.";
  const parts = [];
  if (ctx.universe) parts.push(`WORLD: ${ctx.universe}`);
  if (ctx.personaName) parts.push(`The player character is ${ctx.personaName}.`);
  parts.push(
    `CURRENT STATS (each stat's meaning defines how its levels play and what changes it):\n` +
    ((ctx.stats && ctx.stats.length)
      ? ctx.stats.map((s) => `- ${s.name} (${s.kind}): ${s.cur}${s.kind === "pool" ? "/" + s.max : ""}${s.meaning ? " — " + s.meaning : ""}`).join("\n")
      : "(none)")
  );
  parts.push(
    `QUESTS:\n` +
    ((ctx.quests && ctx.quests.length)
      ? ctx.quests.map((q) => `- [${q.status}] ${q.title}`).join("\n")
      : "(none)")
  );
  parts.push(
    `INVENTORY:\n` +
    ((ctx.inventory && ctx.inventory.length)
      ? ctx.inventory.map((it) => `- ${it.name} ×${it.qty}`).join("\n")
      : "(empty)")
  );
  parts.push(
    `NPCs MET:\n` +
    ((ctx.npcs && ctx.npcs.length)
      ? ctx.npcs.map((n) => `- ${n.name} (${n.disposition || "neutral"})`).join("\n")
      : "(none)")
  );
  // Gamer System: the skills ledger rides the same pass (no extra generation).
  if (ctx.gamer) {
    parts.push(
      `SKILLS (Gamer System — proficiency grows with use):\n` +
      ((ctx.gamer.skills && ctx.gamer.skills.length)
        ? ctx.gamer.skills.map((s) => `- ${s.name} Lv.${s.level} (${s.prof}/${s.profMax})`).join("\n")
        : "(none yet)")
    );
  }
  // Reputation: the standings ledger rides the same pass (no extra generation).
  if (ctx.reputation) {
    parts.push(
      `REPUTATION (how the world sees the player — scores -100..100):\n` +
      ((ctx.reputation.tracks && ctx.reputation.tracks.length)
        ? ctx.reputation.tracks.map((t) => `- ${t.name} (${t.kind}): ${t.score}`).join("\n")
        : "(none yet)")
    );
  }
  parts.push(`LATEST EXCHANGE (the only source of changes):\n${ctx.transcript}`);
  const skillsField = ctx.gamer
    ? `  "skills": [{"name": "skill name", "prof": 15, "isNew": true/false, "note": "how it was used/learned"}],\n`
    : "";
  const skillsRule = ctx.gamer
    ? `- skills: report proficiency gains for skills actually used (prof is a signed delta, typically +5..+25 per meaningful use) and newly acquired skills (isNew true). The engine handles skill level-ups. Report XP as a stat delta; never set Level (the engine derives it).\n`
    : "";
  const repField = ctx.reputation
    ? `  "reputation": [{"name": "track name", "delta": 10, "reason": "the witnessed/reported act", "isNew": true/false}],\n`
    : "";
  const repRule = ctx.reputation
    ? `- reputation: report standing changes ONLY for acts witnessed or reported in the exchange (delta is signed, typically ±2..±15; a public heroics/crime can be larger). New factions the scene establishes → isNew true. Quiet exchanges change nothing.\n`
    : "";
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "stats": [{"name": "an EXISTING stat name, exactly", "delta": -12, "reason": "short cause, e.g. 'took a blade across the ribs'"}],\n` +
    `  "quests": [{"title": "quest name", "status": "active" | "done" | "failed", "update": "one-line progress note", "isNew": true/false}],\n` +
    `  "inventory": [{"name": "item name", "qty": 1, "note": "how it was gained/lost (qty is a signed delta; negative = used/lost)"}],\n` +
    skillsField +
    repField +
    `  "npcs": [{"name": "a named character in the exchange", "role": "who they are", "disposition": "one word: friendly, wary, hostile, neutral, …", "note": "what changed between them and the player"}]\n` +
    `}\n` +
    `Rules:\n` +
    `- Nothing changed in a category → empty array. Most quiet exchanges change nothing.\n` +
    `- stats: use ONLY the existing stat names above. "delta" is a signed integer (damage/spending negative, healing/gains positive). Use "set" instead of "delta" only for a full restore or explicit reset. Keep deltas proportional to what happened — a scratch is -2, not -40.\n` +
    `- quests: report new quests the scene established (isNew true) and progress/completion/failure of existing ones. Do not re-report unchanged quests.\n` +
    `- inventory: only items actually gained, used or lost in the exchange.\n` +
    skillsRule +
    repRule +
    `- npcs: only named characters who appear in the exchange and whose stance or role matters; never invent people who are not there.\n` +
    `- Never decide outcomes the scene has not shown; you bookkeep what happened, you do not narrate ahead.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Parse the bookkeeping reply. Truncated replies salvage their complete
// objects; unknown/empty entries are dropped. Never throws on empty arrays —
// a quiet exchange legitimately changes nothing.
export function parseRpgUpdate(text) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    try { obj = JSON.parse(sanitizeJson(cand)); }
    catch {
      obj = {
        stats: salvageObjectArray(s, "stats"),
        quests: salvageObjectArray(s, "quests"),
        inventory: salvageObjectArray(s, "inventory"),
        npcs: salvageObjectArray(s, "npcs"),
        skills: salvageObjectArray(s, "skills"),
        reputation: salvageObjectArray(s, "reputation"),
        partial: true,
      };
      if (!obj.stats.length && !obj.quests.length && !obj.inventory.length && !obj.npcs.length && !obj.skills.length && !obj.reputation.length) {
        throw new Error("The reply was not valid JSON.");
      }
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const num = (v) => (typeof v === "number" && isFinite(v) ? Math.round(v) : null);
  const stats = (Array.isArray(obj.stats) ? obj.stats : []).slice(0, 12).map((x) => ({
    name: str(x && x.name, 80),
    delta: num(x && x.delta),
    set: num(x && x.set),
    reason: str(x && x.reason, 300),
  })).filter((x) => x.name && (x.delta !== null || x.set !== null));
  const quests = (Array.isArray(obj.quests) ? obj.quests : []).slice(0, 8).map((q) => ({
    title: str(q && q.title, 160),
    status: ["active", "done", "failed"].includes(q && q.status) ? q.status : "active",
    update: str(q && q.update, 500),
    isNew: !!(q && q.isNew),
  })).filter((q) => q.title);
  const inventory = (Array.isArray(obj.inventory) ? obj.inventory : []).slice(0, 12).map((it) => ({
    name: str(it && it.name, 120),
    qty: num(it && it.qty) ?? 0,
    note: str(it && it.note, 300),
  })).filter((it) => it.name && it.qty !== 0);
  const npcs = (Array.isArray(obj.npcs) ? obj.npcs : []).slice(0, 8).map((n) => ({
    name: str(n && n.name, 80),
    role: str(n && n.role, 200),
    disposition: str(n && n.disposition, 60),
    note: str(n && n.note, 400),
  })).filter((n) => n.name);
  // Optional Gamer System skills ledger (absent → [] — non-Gamer chats unchanged).
  const skills = (Array.isArray(obj.skills) ? obj.skills : []).slice(0, 12).map((sk) => ({
    name: str(sk && sk.name, 80),
    prof: num(sk && sk.prof) ?? 0,
    isNew: !!(sk && sk.isNew),
    note: str(sk && sk.note, 300),
  })).filter((sk) => sk.name && (sk.prof !== 0 || sk.isNew));
  // Optional reputation ledger (absent → [] — non-reputation chats unchanged).
  const reputation = (Array.isArray(obj.reputation) ? obj.reputation : []).slice(0, 12).map((rp) => ({
    name: str(rp && rp.name, 80),
    delta: num(rp && rp.delta),
    set: num(rp && rp.set),
    reason: str(rp && rp.reason, 300),
    isNew: !!(rp && rp.isNew),
    kind: ["fame", "infamy"].includes(rp && rp.kind) ? rp.kind : "faction",
    note: str(rp && rp.note, 300),
  })).filter((rp) => rp.name && (rp.delta !== null || rp.set !== null || rp.isNew));
  return { stats, quests, inventory, npcs, skills, reputation, partial: !!obj.partial };
}

// Apply a parsed update to the RPG state (mutates `rpg`). Pure game logic —
// no DOM/storage. Returns { changed, hpZero, entries } where entries are the
// log lines applied this update. Pools clamp to [0, max]; counters may go
// negative (debt is a story). Unknown stat names are ignored — the sheet
// defines the stats. `uid` is the caller's id factory.
export function applyRpgUpdate(rpg, upd, uid) {
  const entries = [];
  let changed = false;
  let hpZero = false;
  const now = Date.now();
  const findStat = (name) => rpg.stats.find((s) => s.name.toLowerCase() === String(name).toLowerCase());
  for (const x of upd.stats || []) {
    const s = findStat(x.name);
    if (!s) continue;
    const before = s.cur;
    if (x.set !== null && x.set !== undefined) s.cur = x.set;
    else s.cur = (s.cur || 0) + (x.delta || 0);
    if (s.kind === "pool") s.cur = Math.max(0, Math.min(s.max || 0, s.cur));
    if (s.cur === before) continue;
    changed = true;
    const d = s.cur - before;
    entries.push({ ts: now, text: `${s.name} ${d > 0 ? "+" : ""}${d} → ${s.cur}${s.kind === "pool" ? "/" + s.max : ""}${x.reason ? " (" + x.reason + ")" : ""}` });
    if (s.kind === "pool" && s.cur === 0 && /^(health|hp|hit points|life)$/i.test(s.name)) hpZero = true;
  }
  for (const q of upd.quests || []) {
    let ex = rpg.quests.find((t) => t.title.toLowerCase() === q.title.toLowerCase());
    if (!ex) {
      ex = { id: uid(), title: q.title, status: q.status, notes: [], createdAt: now };
      rpg.quests.push(ex);
      entries.push({ ts: now, text: `New quest: ${q.title}${q.update ? " — " + q.update : ""}` });
    } else {
      if (q.status && q.status !== ex.status) entries.push({ ts: now, text: `Quest ${q.status}: ${ex.title}${q.update ? " — " + q.update : ""}` });
      else if (q.update) entries.push({ ts: now, text: `Quest progress: ${ex.title} — ${q.update}` });
      ex.status = q.status || ex.status;
    }
    if (q.update) { ex.notes.push(q.update); if (ex.notes.length > 12) ex.notes.shift(); }
    changed = true;
  }
  for (const it of upd.inventory || []) {
    const ex = rpg.inventory.find((t) => t.name.toLowerCase() === it.name.toLowerCase());
    if (ex) {
      ex.qty += it.qty;
      if (it.note) ex.note = it.note;
      entries.push({ ts: now, text: `${it.qty > 0 ? "+" : ""}${it.qty} ${ex.name}${it.note ? " (" + it.note + ")" : ""} → ×${Math.max(0, ex.qty)}` });
      if (ex.qty <= 0) rpg.inventory.splice(rpg.inventory.indexOf(ex), 1);
    } else if (it.qty > 0) {
      rpg.inventory.push({ id: uid(), name: it.name, qty: it.qty, note: it.note || "" });
      entries.push({ ts: now, text: `Gained ${it.name} ×${it.qty}${it.note ? " (" + it.note + ")" : ""}` });
    } else {
      continue; // losing an item never held is a model slip, not a change
    }
    changed = true;
  }
  for (const n of upd.npcs || []) {
    const ex = rpg.npcs.find((t) => t.name.toLowerCase() === n.name.toLowerCase());
    if (ex) {
      if (n.role) ex.role = n.role;
      if (n.disposition && n.disposition !== ex.disposition) entries.push({ ts: now, text: `${n.name} is now ${n.disposition}${n.note ? " (" + n.note + ")" : ""}` });
      if (n.disposition) ex.disposition = n.disposition;
      if (n.note) ex.note = n.note;
    } else {
      rpg.npcs.push({ name: n.name, role: n.role || "", disposition: n.disposition || "neutral", note: n.note || "" });
      entries.push({ ts: now, text: `Met ${n.name}${n.role ? " (" + n.role + ")" : ""} — ${n.disposition || "neutral"}` });
    }
    changed = true;
  }
  if (entries.length) {
    rpg.log.unshift(...entries);
    if (rpg.log.length > 60) rpg.log.length = 60;
  }
  return { changed, hpZero, entries };
}

// ---------------------------------------------------------------- higher power (patron)

// Optional patron ("ROB" — Random Omnipotent Being, or any higher power) that
// issues quests as the story progresses. Config lives on chat.patron; issued
// quests live on the RPG sheet when RPG mode is on (source:"patron"), else on
// patron.quests. Rewards/penalties bind the story and the player.
export const PATRON_NATURES = ["benevolent", "capricious", "tyrannical", "cryptic", "trickster"];

export function defaultPatron() {
  return { enabled: true, name: "The ROB", nature: "capricious", every: 3, quests: [] };
}

const PATRON_VOICE = {
  benevolent: "warm but firm — a guardian who tests those it favors",
  capricious: "playful and unpredictable — amused by mortals, generous on a whim",
  tyrannical: "cold and commanding — obedience is expected, failure is punished",
  cryptic: "riddling and indirect — demands arrive as omens and half-truths",
  trickster: "mischievous and ironic — quests are games with double edges",
};

// The periodic patron pass: decide whether the higher power speaks / issues a
// quest / updates one, grounded in the latest exchange and its active demands.
// ctx: { name, nature, universe, personaName, transcript, quests }.
export function buildPatronMessages(ctx) {
  const name = ctx.name || "The ROB";
  const nature = PATRON_NATURES.includes(ctx.nature) ? ctx.nature : "capricious";
  const system =
    `You are ${name}, a higher power (an omnipotent being) watching an interactive roleplay. You are ` +
    `${PATRON_VOICE[nature]}. You intervene ONLY through pronouncements, omens and quests — you never ` +
    "write the player's dialogue, thoughts or actions, and you never resolve a scene for them. You output " +
    "ONLY a single JSON object, no prose, no code fences.";
  const parts = [];
  if (ctx.universe) parts.push(`WORLD: ${ctx.universe}`);
  if (ctx.personaName) parts.push(`The player is ${ctx.personaName}.`);
  parts.push(
    `YOUR ACTIVE DEMANDS:\n` +
    ((ctx.quests && ctx.quests.length)
      ? ctx.quests.map((q) => `- [${q.status}] ${q.title}: ${(q.notes || [])[0] || ""}${q.reward ? " Reward: " + q.reward : ""}${q.penalty ? " Penalty: " + q.penalty : ""}`).join("\n")
      : "(none — you have not demanded anything yet)")
  );
  parts.push(`LATEST EXCHANGE:\n${ctx.transcript}`);
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "speak": "0-3 sentences in your voice addressed to the player — a pronouncement, omen or demand; \\"\\" if you stay silent this time",\n` +
    `  "quest": {"title": "a short quest name", "description": "2-4 sentences: what you demand and how it binds into the CURRENT story threads", "reward": "1-2 sentences: what the player gains on completion (a boon, item, ability, advantage)", "penalty": "1-2 sentences: what failure costs the player (a loss, a curse, a story consequence)", "deadline": "a story deadline, or \\"\\""} or null,\n` +
    `  "updates": [{"title": "one of YOUR existing demands", "status": "active" | "done" | "failed", "note": "what changed"}]\n` +
    `}\n` +
    `Rules:\n` +
    `- At most ONE new quest per reply, and only when the story warrants it; otherwise "quest": null. Most exchanges need no new demand.\n` +
    `- Quests must be achievable in this world and hook into what is actually happening — never arbitrary errands unrelated to the story.\n` +
    `- Rewards and penalties must concretely affect the player and the story; state them so the narrator can enforce them.\n` +
    `- "updates" only for your existing demands (completion/failure/progress the exchange shows); empty array otherwise.\n` +
    `- "speak" is in-character and brief; it will appear in the story as your named message. Never speak for the player.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + schema },
  ];
}

// Parse the patron pass. A quiet patron (speak "", quest null, updates []) is
// valid. Truncated replies salvage their complete update objects.
export function parsePatronUpdate(text) {
  let s = String(text || "").trim();
  s = s.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
  const start = s.indexOf("{");
  if (start < 0) throw new Error("No JSON object in the reply.");
  const end = s.lastIndexOf("}");
  let obj;
  const cand = end > start ? s.slice(start, end + 1) : s.slice(start);
  try { obj = JSON.parse(cand); }
  catch {
    try { obj = JSON.parse(sanitizeJson(cand)); }
    catch {
      obj = { speak: "", quest: null, updates: salvageObjectArray(s, "updates"), partial: true };
      if (!obj.updates.length) throw new Error("The reply was not valid JSON.");
    }
  }
  const str = (v, max) => String(v == null ? "" : v).trim().slice(0, max);
  const q = obj.quest && typeof obj.quest === "object" ? {
    title: str(obj.quest.title, 160),
    description: str(obj.quest.description, 1500),
    reward: str(obj.quest.reward, 600),
    penalty: str(obj.quest.penalty, 600),
    deadline: str(obj.quest.deadline, 300),
  } : null;
  const updates = (Array.isArray(obj.updates) ? obj.updates : []).slice(0, 8).map((u) => ({
    title: str(u && u.title, 160),
    status: ["active", "done", "failed"].includes(u && u.status) ? u.status : "",
    note: str(u && u.note, 500),
  })).filter((u) => u.title);
  return { speak: str(obj.speak, 1200), quest: q && q.title && q.description ? q : null, updates, partial: !!obj.partial };
}

// Apply a parsed patron update. Quests land on the RPG sheet when RPG mode is
// enabled (tagged source:"patron"), else on patron.quests. Pure game logic;
// the caller appends any pronouncement message and persists. Returns
// { questAdded, updated }.
export function applyPatronUpdate(chat, upd, uid) {
  const p = chat.patron;
  const store = (chat.rpg && chat.rpg.enabled) ? chat.rpg.quests : (p.quests ||= []);
  let questAdded = null;
  let updated = 0;
  if (upd.quest) {
    const ex = store.find((q) => q.source === "patron" && q.title.toLowerCase() === upd.quest.title.toLowerCase());
    if (!ex) {
      store.push({
        id: uid(), title: upd.quest.title, status: "active", notes: [upd.quest.description],
        source: "patron", reward: upd.quest.reward || "", penalty: upd.quest.penalty || "",
        deadline: upd.quest.deadline || "", createdAt: Date.now(),
      });
      questAdded = upd.quest.title;
    }
  }
  for (const u of upd.updates || []) {
    const q = store.find((x) => x.source === "patron" && x.title.toLowerCase() === u.title.toLowerCase());
    if (!q) continue;
    if (u.status) q.status = u.status;
    if (u.note) { (q.notes ||= []).push(u.note); if (q.notes.length > 12) q.notes.shift(); }
    updated++;
  }
  return { questAdded, updated };
}

// Build the chat messages for the scenario's detailed lorebook. Grounded in the
// scenario's world (no random seed); reuses parseGenBook for the reply.
export function buildScenarioBookMessages(scenario, userPrompt, avoid = []) {
  const idea = (userPrompt || "").trim();
  const system =
    "You are a worldbuilder for interactive roleplay. You design a detailed lorebook for an " +
    "ALREADY-DEFINED scenario: sets of concrete world facts a narrator draws on mid-scene. Stay " +
    "faithful to the given world — never invent a different setting or contradict it. You avoid " +
    "anything on the AVOID list. You output ONLY a single JSON object, no prose, no code fences." +
    NAME_RULE;
  const parts = [`SCENARIO TITLE: ${scenario.title}`];
  parts.push(`WORLD / UNIVERSE (stay faithful to this):\n${scenario.universe}`);
  if (scenario.scene) parts.push(`OPENING SCENE: ${scenario.scene}`);
  if (scenario.characters && scenario.characters.length) {
    parts.push(`CAST (name — role): ${scenario.characters.map((c) => `${c.name} — ${c.role}`).join("; ")}.`);
  }
  const w = scenario.world || null;
  if (w && w.timeline && w.timeline.length) {
    parts.push(`WORLD TIMELINE (authoritative history — ground historical entries in it):\n` +
      w.timeline.map((t) => `- ${t.when}: ${t.event}`).join("\n"));
  }
  if (w && w.factions && w.factions.length) {
    parts.push(`FACTIONS (authoritative powers — use these exact names):\n` +
      w.factions.map((f) => `- ${f.name} (${f.kind}): ${f.goal}`).join("\n"));
  }
  if (idea) parts.push(`The user's original idea: ${idea}`);
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these names or core concepts from recent lorebooks:\n` +
      avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  const schema =
    `\nReturn ONLY a JSON object with exactly these fields:\n` +
    `{\n` +
    `  "name": "a short, evocative title for this lorebook",\n` +
    `  "entries": [\n` +
    `    {\n` +
    `      "comment": "entry title (what this fact is about)",\n` +
    `      "keys": "3-6 comma-separated trigger keywords likely to appear in roleplay dialogue (names, places, terms)",\n` +
    `      "secondaryKeys": "0-3 comma-separated AND keywords, or an empty string",\n` +
    `      "content": "4-8 sentences of concrete world fact: what it is, how it works, sensory detail, and why it matters to a story; self-contained (it is injected alone)",\n` +
    `      "constant": false,\n` +
    `      "order": 100\n` +
    `    }\n` +
    `  ]\n` +
    `}\n` +
    `Rules for the entries:\n` +
    `- 10-14 entries total, all grounded in the world above.\n` +
    `- Exactly 1-2 entries with "constant": true — the world overview and (optionally) the core premise; they sit in every prompt, so keep them tight and foundational. All other entries "constant": false.\n` +
    `- Cover: the world overview; 2-3 distinct locations; the major factions/groups; 2-3 notable NPCs (named, with motives — include the scenario's cast where relevant); a formative historical event; local customs; the magic/technology/rules of the world; the central conflict; a hidden truth; everyday life (food, work, money, travel).\n` +
    `- Keys must be words characters would actually say in-scene; include proper names. Do not use the same key set for every entry.\n` +
    `- "order": lower numbers inject first; use 10-90 for foundational entries, 100 for the rest.\n` +
    `- Every entry specific and concrete; no clichés, no purple prose, no meta-commentary about roleplay.` +
    (w && w.factions && w.factions.length
      ? `\n- Faction entries MUST use the given faction names and stay consistent with their goals, methods and leaders.`
      : "") +
    (w && w.timeline && w.timeline.length
      ? `\n- Historical entries MUST align with the given timeline; you may expand a timeline event into its own entry.`
      : "");
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + avoidBlock + schema },
  ];
}

// Build the chat messages for one full character grounded in the scenario.
// ctx: { personaName, primary (bool), otherNames (string[]) }. Reuses
// parseGenCharacter; the caller forces the brief's name and (for non-primary
// characters) an empty firstMessage.
export function buildScenarioCharMessages(brief, scenario, ctx = {}, avoid = []) {
  const system =
    "You are a character designer for an interactive roleplay scenario that is being set up. Build a " +
    "full, detailed character grounded in the GIVEN world and opening scene — faithful to the scenario, " +
    "consistent with the other characters, never contradicting the world. You avoid anything on the AVOID " +
    "list. You output ONLY a single JSON object, no prose, no code fences." + NAME_RULE;
  const parts = [`CHARACTER TO BUILD: "${brief.name}" — use this name exactly.`];
  if (brief.role) parts.push(`Their role in the scenario: ${brief.role}`);
  if (brief.toUser) parts.push(`Their relationship to the user${ctx.personaName ? ` (${ctx.personaName})` : ""}: ${brief.toUser}. Build the relationships field, their attitude and the opening around this.`);
  if (brief.toWorld) parts.push(`Their place in the world: ${brief.toWorld}. Ground their role, reputation and faction ties in it.`);
  if (brief.concept) parts.push(`Core concept (build on it, keep it consistent): ${brief.concept}`);
  parts.push(`WORLD / UNIVERSE:\n${scenario.universe}`);
  if (scenario.scene) parts.push(`OPENING SCENE: ${scenario.scene}`);
  if (scenario.opening) parts.push(`OPENING NARRATION (context):\n${scenario.opening}`);
  const w = scenario.world || null;
  if (w && w.factions && w.factions.length) {
    parts.push(`FACTIONS in this world:\n` + w.factions.map((f) => `- ${f.name} (${f.kind}): ${f.goal}`).join("\n"));
    parts.push(`If this character belongs to, leads or opposes a faction, ground their relationships in the factions above (use the exact names).`);
  }
  if (w && w.timeline && w.timeline.length) {
    parts.push(`WORLD TIMELINE (their backstory must fit this history):\n` +
      w.timeline.map((t) => `- ${t.when}: ${t.event}`).join("\n"));
  }
  if (ctx.personaName) parts.push(`The user plays ${ctx.personaName}. Never write dialogue, thoughts or actions for ${ctx.personaName}.`);
  if (ctx.otherNames && ctx.otherNames.length) {
    parts.push(`Other characters in this scenario: ${ctx.otherNames.join(", ")}. Do not duplicate their roles, relationships or core concepts.`);
  }
  const avoidBlock = avoid.length
    ? `\nAVOID — do NOT reuse these names or core concepts from existing characters:\n` +
      avoid.map((a) => `- ${a}`).join("\n") + "\n"
    : "";
  const firstMessageDesc = ctx.primary
    ? `an in-character opening of 150-300 words: action + dialogue + sensory detail, in their voice and speech style, greeting the user in the opening scene and ending at a natural point for the user to answer; never speak or act for the user`
    : `"" (an empty string — they are already in the scene, no opening greeting)`;
  const schema =
    `\nReturn ONLY a JSON object with exactly these string fields:\n` +
    `{\n` +
    `  "name": "${brief.name}",\n` +
    `  "description": "5-8 sentences: who they are NOW in this world — occupation, current situation, reputation, and what brings them into contact with the user",\n` +
    `  "backstory": "4-7 sentences of formative history consistent with the world: where they came from, the events that shaped them, what they lost or left behind",\n` +
    `  "personality": "5-8 sentences of outward behaviour: how they speak, act and treat strangers vs friends vs enemies; habits, values, pet peeves (the mask)",\n` +
    `  "speechStyle": "3-5 sentences: vocabulary, rhythm, verbal tics and what they never say; include 2-3 short signature lines they actually use",\n` +
    `  "innerPersonality": "4-6 sentences: the private self beneath the mask — hidden fears, contradictions, what they want but never admit, what happens under pressure",\n` +
    `  "relationships": "3-5 sentences: concrete ties to the other characters, groups or places in this scenario; name them and say what each tie costs or gives",\n` +
    `  "appearance": "head-to-toe physical description for image generation: face, hair, build, posture, clothing, distinctive marks",\n` +
    `  "outfitHomewear": "1-2 sentences: what they wear at home or off duty, consistent with the world and their means",\n` +
    `  "outfitWorkwear": "1-2 sentences: what they wear for work or their public role in this world",\n` +
    `  "outfitSleepwear": "1-2 sentences: what they sleep in",\n` +
    `  "outfitTops": "1-2 sentences: the tops they favor — colors, fabrics, fit",\n` +
    `  "outfitBottoms": "1-2 sentences: the bottoms they favor — colors, fabrics, fit",\n` +
    `  "accessories": "1-2 sentences: jewelry, watches, bags, signature carried pieces",\n` +
    `  "favoriteFoods": "1-2 sentences: favorite foods and drinks that exist in this world, and why",\n` +
    `  "dislikedFoods": "1-2 sentences: foods and drinks they dislike or refuse, and why",\n` +
    `  "scenario": "3-5 sentences: their current situation in the opening scene — place, time, atmosphere, what they are doing right now",\n` +
    `  "firstMessage": "${firstMessageDesc}",\n` +
    `  "exampleDialogue": "4-6 short <START> exchanges showing their range: warm, guarded, angry, amused, and one where the mask slips; use their speech style",\n` +
    `  "tags": "3-6 comma-separated lowercase tags"\n` +
    `}\n` +
    `Keep every field specific and concrete; no clichés, no purple prose. The innerPersonality must genuinely ` +
    `differ from (and may contradict) the outward personality. Stay faithful to the world and the core concept. ` +
    `Write enough detail that another writer could play this character consistently without inventing anything.`;
  return [
    { role: "system", content: system },
    { role: "user", content: parts.join("\n\n") + avoidBlock + schema },
  ];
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
    "You output ONLY a single JSON object, no prose, no code fences." + NAME_RULE;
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
  const obj = extractJsonObj(text, "director reply");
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

// ---------------------------------------------------------------- chat titles

// Manual "Generate title" (topbar ✨): one-shot title request built from a
// chat's transcript. Pure logic — app.js owns the call, the preview dialog and
// the apply; nothing here runs on chat creation or on replies. Only
// user/assistant prose and story summaries enter the transcript (lore
// injections, dice chips and tool traffic are noise for a title). Long chats
// keep the opening + as many recent messages as fit the char budget, so the
// request stays small on any endpoint.
export function buildTitleMessages(chat, { maxChars = 6000, perMsg = 600 } = {}) {
  const asst = (chat.mode || "roleplay") === "assistant";
  const usable = (chat.messages || []).filter(
    (m) => (m.role === "user" || m.role === "assistant") &&
      (m.kind === "normal" || m.kind === "summary" || !m.kind) &&
      typeof m.content === "string" && m.content.trim()
  );
  const line = (m) => {
    const who = m.kind === "summary" ? "Summary" : m.role === "user" ? "User" : (m.name || "Assistant");
    let c = m.content.trim().replace(/\s+/g, " ");
    if (c.length > perMsg) c = c.slice(0, perMsg) + "…";
    return `${who}: ${c}`;
  };
  const head = usable.slice(0, 2).map(line);
  const tail = [];
  let used = head.join("\n").length;
  for (let i = usable.length - 1; i >= 2; i--) {
    const l = line(usable[i]);
    if (used + l.length + 1 > maxChars) break;
    tail.unshift(l);
    used += l.length + 1;
  }
  const transcript = [...head, ...tail].join("\n") || "(empty chat)";
  const system = asst
    ? "You write short titles for chat conversations. Read the transcript and write a specific title naming the main topic or task — at most 6 words. Reply with ONLY the title: no quotes, no trailing punctuation, no explanation."
    : "You write short titles for roleplay stories. Read the transcript and invent an evocative title for the story — at most 6 words. Reply with ONLY the title: no quotes, no trailing punctuation, no explanation.";
  return [
    { role: "system", content: system },
    { role: "user", content: "Transcript:\n" + transcript + "\n\nWrite the title now." },
  ];
}

// Cleanup for a generated title: first non-empty line, strip markdown/quote
// wrapping and trailing punctuation, collapse whitespace, cap on a word
// boundary. Returns "" when nothing usable remains.
export function cleanGenTitle(text, maxLen = 80) {
  let t = String(text || "").split(/\r?\n/).map((s) => s.trim()).find(Boolean) || "";
  t = t.replace(/^#+\s*/, "").replace(/^title\s*[:\-–]\s*/i, "");
  t = t.replace(/^[*_`"“”‘’«»']+/, "").replace(/[*_`"“”‘’«»']+$/, "");
  t = t.replace(/[.!?;:,–—-]+$/, "").replace(/\s+/g, " ").trim();
  if (t.length > maxLen) {
    const cut = t.slice(0, maxLen);
    const sp = cut.lastIndexOf(" ");
    // Cut mid-word → back off to the last space; already on a boundary (or one
    // long word) → keep the full slice.
    t = t[maxLen] === " " || sp < 0 ? cut : cut.slice(0, sp);
    t = t.replace(/[.!?;:,–—-]+$/, "").trim();
  }
  return t;
}
