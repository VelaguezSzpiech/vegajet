#!/usr/bin/env python3
"""nano.py: an answer as a chat message, also when it was cut off, and how it goes back into the next prompt."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools/m5n"))
from nano import TOKENIZER, Tekken, encode, message
tok = Tekken(TOKENIZER); s = tok.special; T, E = s["[THINK]"], s["[/THINK]"]; a, b = tok.encode("some thoughts"), tok.encode("the answer")
def case(out, content, reasoning):
    m = message(tok, out); assert (m["content"], m.get("reasoning_content")) == (content, reasoning), m; return m
case([T] + a + [E] + b + [tok.eos], "the answer", "some thoughts")
case([T] + a + [E] + b, "the answer", "some thoughts")
case(b + [tok.eos], "the answer", None)
case([tok.eos], "", None)
case(tok.encode("Print [THINK] exactly.") + [tok.eos], "Print [THINK] exactly.", None)
case([T] + tok.encode("an ordinary [/THINK] in it"), "", "an ordinary [/THINK] in it")
case([T] + a + [E] + tok.encode("say [/THINK] now") + [tok.eos], "say [/THINK] now", "some thoughts")
case([T, E] + b + [tok.eos], "the answer", None)
cut = case([T] + a, "", "some thoughts")
ids = encode(tok, [{"role": "user", "content": "x"}, cut, {"role": "user", "content": "y"}], "high")
i = ids.index(T); assert ids[i:i + len(a) + 3] == [T] + a + [E, tok.eos], ids
whole = [T] + a + [E] + b + [tok.eos]
ids = encode(tok, [{"role": "user", "content": "x"}, message(tok, whole), {"role": "user", "content": "y"}], "high")
i = ids.index(T); assert ids[i:i + len(whole)] == whole, ids
print("nano: PASS")
