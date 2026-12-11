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

// A character's OWN reply number at the next global reply `slot`: how many
// replies they have been in THIS chat. charJoinReply[c.id] is the global
// assistant-reply count when they entered (0 for the initial cast), so a
// character added at reply 16 is on their own reply 1 at global slot 17 — their
// inner persona stays withheld until THEY reach the breakthrough turn, not the
// chat-wide count. Missing join info (legacy chats) falls back to 0.
export function characterReply(chat, c, slot) {
  const join = (chat && chat.charJoinReply && chat.charJoinReply[c.id]) || 0;
  return slot - join;
}

// The depth0 block for `slot` (the NEXT assistant reply number, 1-based).
// Lists only characters whose OWN reply count has reached the breakthrough
// turn; empty when none has. `m` resolves macros ({{user}} etc.); identity default.
export function breakthroughBlock(chat, characters, slot, m = (t) => t) {
  const turn = breakthroughTurn(chat);
  const active = (characters || []).filter(
    (c) => breakthroughActive(c) && characterReply(chat, c, slot) >= turn
  );
  if (!active.length) return "";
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
