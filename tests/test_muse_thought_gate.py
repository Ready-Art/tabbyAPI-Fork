"""CPU unit test: Muse-aware ThoughtPhaseFilter must skip recipient headers and
never feed them to the grammar (the kbnf try_accept_new_token crash)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backends.exllamav2.grammar import ThoughtGateSpec, ThoughtPhaseFilter

START = [328, 19669, 200023]   # " to=self<|message|>"
END = [200024]                 # "<|eom|>"
MSG = 200023                   # "<|message|>"
ANSWER = {100, 101, 102}       # tokens the grammar accepts (JSON content)


class MockInner:
    model = None
    tokenizer = None

    def __init__(self):
        self.fed = []
        self.begun = 0

    def begin(self, prefix_str):
        self.begun += 1
        self.fed = []

    def feed(self, t):
        if int(t) not in ANSWER:
            raise ValueError("rejected token %d (grammar)" % int(t))
        self.fed.append(int(t))

    def clone(self):
        return MockInner()


def make_gate(initial="armed"):
    spec = ThoughtGateSpec(START, END, initial, muse_channel=True)
    inner = MockInner()
    f = ThoughtPhaseFilter(inner, spec)
    return f, inner


def run(name, tokens, expect_fed, initial="armed"):
    f, inner = make_gate(initial)
    try:
        for t in tokens:
            f.feed(t)
    except ValueError as e:
        print("FAIL %s: crash %s" % (name, e))
        return False
    ok = inner.fed == expect_fed
    print("%s %s: fed=%s expect=%s state=%s"
          % ("PASS" if ok else "FAIL", name, inner.fed, expect_fed, f.state))
    return ok


def main():
    results = []
    # 1. No thinking, straight to a commentary/tool answer header.
    results.append(run("tool_no_think",
                       [328, 999, MSG, 100, 101], [100, 101]))
    # 2. Thinking channel then answer header.
    results.append(run("think_then_answer",
                       [328, 19669, MSG, 50, 51, END[0], 328, 999, MSG, 100, 101],
                       [100, 101]))
    # 3. Bare answer (model skips channels entirely).
    results.append(run("bare_answer", [100, 101, 102], [100, 101, 102]))
    # 4. Multi-token tool recipient header.
    results.append(run("multitok_tool",
                       [328, 700, 701, MSG, 100], [100]))
    # 5. Self thought only (no answer yet) -> grammar stays inert.
    f, inner = make_gate()
    for t in [328, 19669, MSG, 50, 51]:
        f.feed(t)
    ok = inner.fed == [] and f.state == "thought"
    print("%s thought_inert: fed=%s state=%s" % ("PASS" if ok else "FAIL", inner.fed, f.state))
    results.append(ok)
    print("ALL PASS" if all(results) else "SOME FAILED")


if __name__ == "__main__":
    main()
