"""CPU tests: stop strings must bound the ANSWER, not the thought channel.

Regression: /chat unconditionally adds a roleplay stop string ("\\n<Persona>:").
Matched against the raw decoded stream it fired INSIDE the thought channel (the
model plans a persona line there), ending generation with the thought visible and
no reply. _ThoughtPhaseGate confines matching to the answer phase.

Run on a box with the backend deps installed (rig):
    python tests/test_stop_string_thought_gate.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Prime the module graph the way the app does (backend-first hits a circular import).
import common.model  # noqa: F401
from backends.exllamav2.fork_generator import _StopStringMatcher, _ThoughtPhaseGate

EOM = "<|eom|>"
ANSWER_HDR = "<|start|>assistant to=user<|message|>"
SELF_HDR = " to=self<|message|>"


def muse_settings(start_open=True, budget=4096):
    return types.SimpleNamespace(
        reasoning_start_tag=SELF_HDR,
        reasoning_end_tag=EOM,
        reasoning_channel_tag=" to=",
        reasoning_self_channel=" to=self",
        reasoning_budget_start_open=start_open,
        reasoning_budget_tokens=budget,
    )


def gemma_settings(start_open=True):
    return types.SimpleNamespace(
        reasoning_start_tag="<|channel>",
        reasoning_end_tag="<channel|>",
        reasoning_budget_start_open=start_open,
    )


def run(matcher, full, chunk=7):
    """Feed a growing stream exactly like the driver: seg = full[len(emitted):]."""
    emitted = ""
    stopped = None
    n = 0
    while n < len(full):
        n = min(len(full), n + chunk)
        cur = full[:n]
        seg = cur[len(emitted):]
        if not seg:
            continue
        emit, matched, hold = matcher.feed(seg, cur)
        if matched is not None:
            emitted += emit
            stopped = matched
            break
        if not hold and emit:
            emitted += emit
    return emitted, stopped


def main():
    fails = []

    def check(name, cond, extra=""):
        print(("PASS " if cond else "FAIL ") + name + (("  " + extra) if extra else ""))
        if not cond:
            fails.append(name)

    STOP = "\nHarlan:"
    thought = ("* Scene: The tent is stifling.\n"
               "Harlan: asks about the word\n"
               "* Climax: Ron walks in. Thor looks up.")
    answer = "The hammer does not move. Ron steps inside."

    # 1. The reported failure: the persona line appears INSIDE the thought.
    # It must NOT stop generation, and the whole thought must still be emitted.
    full = thought + EOM + ANSWER_HDR + answer
    m = _StopStringMatcher([STOP], _ThoughtPhaseGate(muse_settings()))
    emitted, stopped = run(m, full)
    check("persona line inside thought does NOT stop", stopped is None, f"stopped={stopped!r}")
    check("full thought + answer emitted", emitted == full, f"len={len(emitted)}/{len(full)}")

    # 2. Without the gate the old behaviour stops mid-thought (the bug).
    m_old = _StopStringMatcher([STOP])
    emitted_old, stopped_old = run(m_old, full)
    check("ungated matcher reproduces the bug", stopped_old == STOP)
    check("ungated run loses the reply", ANSWER_HDR not in emitted_old)

    # 3. The stop string still fires in the ANSWER (persona protection intact).
    full2 = thought + EOM + ANSWER_HDR + answer + "\nHarlan: speak now"
    m2 = _StopStringMatcher([STOP], _ThoughtPhaseGate(muse_settings()))
    emitted2, stopped2 = run(m2, full2)
    check("persona line in the ANSWER still stops", stopped2 == STOP)
    check("answer text up to the stop is emitted",
          emitted2 == thought + EOM + ANSWER_HDR + answer, f"tail={emitted2[-40:]!r}")

    # 4. Gate offsets: still thinking -> None.
    g = _ThoughtPhaseGate(muse_settings())
    check("thought-only stream -> still thinking", g.answer_start(thought) is None)
    check("after closer -> answer offset",
          g.answer_start(thought + EOM) == len(thought) + len(EOM))
    check("no thought at all -> whole stream is answer",
          _ThoughtPhaseGate(muse_settings(start_open=False)).answer_start(answer) == 0)

    # 5. Muse transition to a non-self recipient WITHOUT <|eom|> also ends thought.
    g2 = _ThoughtPhaseGate(muse_settings())
    direct = thought + ANSWER_HDR + answer
    check("non-self header ends thought without a closer",
          g2.answer_start(direct) is not None)
    m3 = _StopStringMatcher([STOP], g2)
    _, st3 = run(m3, direct)
    check("persona line in thought still ignored on direct transition", st3 is None)

    # 6. A thought RE-OPEN after a close is guarded again.
    g3 = _ThoughtPhaseGate(muse_settings())
    reopen = thought + EOM + SELF_HDR + "\nHarlan: again"
    check("re-opened thought -> still thinking", g3.answer_start(reopen) is None)

    # 7. Gemma: same protection with its own tags.
    gfull = "plan\nHarlan: line" + "<channel|>" + answer
    mg = _StopStringMatcher([STOP], _ThoughtPhaseGate(gemma_settings()))
    eg, sg = run(mg, gfull)
    check("gemma: persona line inside thought does not stop", sg is None)
    check("gemma: full stream emitted", eg == gfull)

    # 8. No reasoning tags (reasoning off) -> matcher unchanged.
    off = _StopStringMatcher([STOP], _ThoughtPhaseGate(types.SimpleNamespace()))
    _, so = run(off, full)
    check("reasoning off -> behaviour unchanged", so == STOP)

    # 9. Partial-match hold still works in the answer phase.
    m4 = _StopStringMatcher([STOP], _ThoughtPhaseGate(muse_settings()))
    part = thought + EOM + ANSWER_HDR + answer + "\nHarl"
    e4, s4 = run(m4, part)
    # hold retains the WHOLE trailing segment that ends in a partial match (the
    # existing matcher semantics), so the last few answer chars are withheld too.
    check("partial stop in answer is held, not emitted",
          s4 is None and len(e4) < len(thought + EOM + ANSWER_HDR + answer)
          and (thought + EOM + ANSWER_HDR + answer).startswith(e4),
          f"tail={e4[-20:]!r}")

    print()
    if fails:
        print(f"{len(fails)} FAILED: {fails}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
