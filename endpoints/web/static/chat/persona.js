// Roleplay Chat — Inner Persona Breakthrough.
// Port of the Synthetic Dataset Generator's persona breakthrough design
// (docs/prompts-and-characters.md, v10.0) to the interactive chat client.
//
// A character's `personality` is the OUTWARD behaviour (the mask) and stays in
// the static profile. Their `innerPersonality` is the PRIVATE self beneath it.
// With breakthrough enabled for a character, the inner persona is WITHHELD from
// the profile on early turns and re-injected as an INNER PERSONA BREAKTHROUGH
// block from the breakthrough turn onward, so the model portrays an authentic
// interior life only once the scene "breaks through" — the mask shown first,
// the face revealed later.
//
// Cache contract (same as Scene Cast): the block is EPHEMERAL and ALWAYS depth0
// — appended to the final user message at request-build time, never persisted
// into history, never in the system prompt. Before the breakthrough turn there
// is no block; from it on the block is byte-identical every turn (the personas
// do not change), so the raw history stays a valid cached prefix and only the
// block's own tail tokens are ever recomputed.

export const DEFAULT_BREAKTHROUGH_TURN = 2;

// A character participates only when the toggle is on AND they have an inner
// persona to reveal. Outward personality always stays in the profile.
export function breakthroughActive(c) {
  return !!(c && c.personaBreakthrough && c.innerPersonality && String(c.innerPersonality).trim());
}

export function breakthroughTurn(chat) {
  const t = Math.round((chat && chat.settings && chat.settings.personaBreakthroughTurn) ?? DEFAULT_BREAKTHROUGH_TURN);
  return Math.max(1, Math.min(200, t || DEFAULT_BREAKTHROUGH_TURN));
}

// The depth0 block for `slot` (the NEXT assistant reply number, 1-based).
// Empty before the breakthrough turn or when no character participates.
// `m` resolves macros ({{user}} etc.); defaults to identity.
export function breakthroughBlock(chat, characters, slot, m = (t) => t) {
  const active = (characters || []).filter(breakthroughActive);
  if (!active.length || slot < breakthroughTurn(chat)) return "";
  const lines = active.map(
    (c) => `${c.name}'s inner persona (private self, surfacing now): ${m(String(c.innerPersonality).trim())}`
  );
  return (
    "--- INNER PERSONA BREAKTHROUGH ---\n" +
    "The conversation has been going long enough that the outward mask starts to slip. From this " +
    "point on, let the character's private inner persona surface underneath their usual manner: " +
    "their hidden hopes, fears, and vulnerabilities can now shape their words, but the outward " +
    "behaviour described in the profile still governs how things are delivered. Do not announce " +
    "the shift; let it show through in tone and word choice.\n" +
    lines.join("\n") + "\n" +
    "--- END INNER PERSONA BREAKTHROUGH ---"
  );
}
