---
name: prompt-prefix-reuse-divergence-diagnosis
description: "Diagnose why a local engine re-reads the whole prompt in a real agent session instead of reusing its KV/recurrent state, offline and with no GPU: capture the client's next request body, prove whether the client altered it, and test the tokenizer round-trip that an all-or-nothing prefix match depends on."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

The system GPUQ guide supersedes older queue commands, power figures and locking examples below. Preserve stricter project gates.


# Diagnosing "the engine re-reads the whole prompt" in a real agent session

Use when a served local model shows a 100-200 s prefill on a turn that should have been a cached continuation, and
the engine's own log prints `prompt N tokens = R reused + F read` with `R = 0`.

## 0. Read the engine's own numbers first

`grep -E 'prompt [0-9]+ tokens =' <engine log>` gives per turn: total, reused, fresh, prefill ms, generated.
Reuse is usually near-perfect on the good turns; the question is only which turns collapse and what they have in
common. Compute the **stored state** of the failing turn: previous prompt + generated tokens. If the new prompt is
shorter than that, the engine is entitled to 0 reuse by construction (`L >= ids.size()`); if it is longer, the
stored sequence and the new prompt diverged somewhere.

## 1. The invariant to test against

A recurrent hybrid engine can only continue a state it has not advanced past: `match_len` typically requires the
WHOLE stored sequence to equal the new prompt's prefix and the prompt to be LONGER. Any one-token difference
anywhere in already-sent history forfeits the entire prefix — there is no partial reuse, and no rewind.

## 2. Prove what the client actually sends (no GPU, no model)

Run an OpenAI-compatible capture endpoint the harness already points at, record every request body, and compare
consecutive bodies message by message. The tool used here: `harnesses/mock-endpoint.py` in the Ornith
qualification package (records bodies, can answer with a tool call or replay a recorded answer verbatim via
`--text-file`). A mock that replays a *recorded* assistant answer is how you separate "client altered it" from
"engine emitted something else": serve the exact recorded text, capture the next body, and compare bytes.
If the client's assistant message is byte-identical, the client is exonerated — do not keep blaming client
pruning/compaction without this test.

## 3. Test the tokenizer round-trip

An all-or-nothing prefix match depends on `tokenize(detokenize(ids)) == ids`. Check it:

```python
# the engine's own tokenizer, from the pack the server loads
import json, pathlib, sys; sys.path.insert(0, '<engine tools dir>')
import strata_tokenizer as ST
p = pathlib.Path('<model>/tokenizer')
v = json.loads((p/'vocab.json').read_text()); t = [None]*len(v)
for n, i in v.items(): t[i] = n
k = ST.Tokenizer(t, (p/'merges.txt').read_text().split('\n'),
                 json.loads((p/'token_type.json').read_text()),
                 json.loads((p/'tokenizer.json').read_text()).get('pre') or 'qwen35',
                 json.loads((p/'tokenizer.json').read_text()).get('special_ids') or None)
s = open('/tmp/assistant-text.txt').read()
print(len(k.encode(s)), len(k.encode(s + '\n')), len(k.encode(s + ' ')))
```

Compare the counts with the engine's generated token count for that turn. In the case that motivated this skill the
engine generated 974 tokens, the re-sent text was 973, and text + trailing newline or space was 974: **the front
end's detokenisation dropped the one trailing whitespace token the engine emitted before its stop token.**
`strata_tokenizer.py` needs `regex`; run it with the serve venv (`$HOME/src/strata-0.2.12/.venv/bin/python`)
from the directory containing the module, not the system python.

## 4. Explain the pattern, then fix the right layer

Check whether the collapsing turns end in plain text while the surviving turns end in a tool call. A tool-call turn
is re-sent through the chat template's structural form and still matches the engine's tokens; a text turn carries
whatever whitespace the detokeniser kept — so only text turns die. That asymmetry is the signature of a
whitespace/round-trip defect, and it is also what falsifies pruning/compaction theories: pruning would not spare
tool turns.

Fix at the front end (keep the whitespace that was detokenised, or render the assistant turn from the engine's ids
rather than from stripped text). Engine-side alternatives are a state checkpoint or a second conversation slot,
which cost VRAM and usually the attention graph buckets / speculative fast path — measure before adopting.

## Traps that cost time here

- A serve process that inherits the window script's `flock` descriptor keeps `run/gpu.lock` held after the script
exits; `flock -n` still fails and a resident engine still holds VRAM. Close it for the child (`setsid ... 9>&-`),
kill the serve by name in the cleanup trap, and verify with `ls -l /proc/<pid>/fd | grep gpu.lock`.
- Client-side settings must be verified to reach the code, not assumed: `Settings.isolated({'compaction.supersedeReads': false})`
reading back `false` while the default instance reads `true` is the check; an A/B where the arms are byte-identical
proves the switch did nothing, not that the run was invalid.
- Never let the failing turn's `finish_reason=length` case be confused with the whitespace case: a truncated turn's
assistant message may be dropped entirely, which makes the next prompt SHORTER than the state (a different defect
with the same symptom).
