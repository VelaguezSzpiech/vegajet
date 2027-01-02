---
name: prefix-reuse-attribution
description: "Attribute why a local engine re-reads a long prompt instead of reusing its prefix in a real agent-client session: split client vs front-end vs engine-state causes offline with a capture endpoint and control runs before spending a GPU window."
---

# Prefix-reuse attribution (no GPU needed)

Use when a local engine serves an agent client and turns that should be cheap (a few hundred fresh tokens) instead
cost a full re-read of a 20–40K prompt. The goal is to place the miss on one of three layers *before* any GPU run:
**client** (what it sends), **front end** (what it forwards / what text it returns), **engine state** (what it kept).

Worked example that produced this: Ornith q36 + OMP, 25–30K context, one turn re-reading 29,420 tokens twice in a row
(219 s each). An assumed client-side cause was falsified in one window; the layer split came from offline data.

## 1. Read the engine's own accounting first

Local engines usually print a per-request line: `prompt N tokens = R reused + F read`, plus `generated G`. Two rules
that fall out of it and that people get wrong:

- `reuse` is often **all-or-nothing**: the whole stored sequence must equal the new prompt's prefix, and the prompt must
  be longer. A recurrent (SSM/conv) state cannot step back, so *one* divergent token anywhere forfeits the entire
  prefix — there is no partial reuse to negotiate.
- the engine commonly stores `prompt + generated − 1` (it reports one more than it keeps). Verify that arithmetic on a
  healthy turn before theorising: `28,167 + 90 − 1 = 28,256` reused on the next turn is normal.

So classify each turn: `reused == prev_prompt + prev_gen − 1` → healthy continuation; `reused == 0` with a longer
prompt → the stored suffix diverged; `0` with a *shorter* prompt → the client truncated history (nothing to fix
engine-side).

## 2. Get the client's exact bytes with a capture endpoint

Point the client at a local mock (e.g. `patterns`: an OpenAI-compatible server on the port the harness hardcodes) that
records request bodies verbatim and can answer with a tool call, so the client produces a real tool-result continuation
without a model. Then diff consecutive bodies **message by message** and report the first differing index.

This is what separates "the client rewrote history" from "the client is faithful":

- run it with the client's pruning/compaction defaults, then with them disabled, and compare the two sequences. If the
  rewrite disappears, you have found a client behaviour; if the run is identical, that theory is dead.
- **verify the setting reaches the code**, not just the config: construct the client's settings object in isolation and
  print the effective value back (`default true` vs `isolated false`). A switch that is silently ignored looks exactly
  like a cause that does not matter.

## 3. Test faithfulness in BOTH directions

One direction is not enough:

- **outbound**: serve a recorded assistant answer verbatim, capture the next request, compare the assistant message to
  what you served (`IDENTICAL: True/False`).
- **inbound**: serve the same answer **with a trailing newline / trailing space** and check the client keeps it.

If both hold, the client is exonerated: any loss happened before it saw the text.

## 4. Then check the front end with its own counter

Front ends usually log their own received-token count per reply (`done: N tokens ... (stop)`). Compare it with the
engine's `generated G`:

- equal → the front end received every token; a token that contributes no text is a stop/special token, which is
  correct behaviour, **not** something to patch;
- smaller → the front end dropped or failed to forward tokens; that is the layer to fix.

Do not patch reply assembly on a token-count discrepancy alone: stopping tokens are counted and are textless by design.

## 5. Only then spend a GPU window

One serve, one load, one binary, both arms at the same power cap, the client setting as the only variable, and the
engine's `reused/fresh` lines as the metric. Keep the initial cold read in the comparison (it is part of the task) and
separate it from the defect turn when reporting.

Report labels that people get wrong: fewer prompt tokens vs faster tokens (a short read shows a *lower* tok/s and that
is not a regression); engine prefill time vs client TTFT (say "not captured" rather than quoting one); power cap per
arm; whether the task itself completed.

## Traps

- A free lock is not an idle card, and a child process that inherits the `flock` fd keeps the lock held after the
  parent exits — close the fd for children (`setsid … 9>&-`) and kill the server by name in the cleanup trap.
- A hypothesis that is real in a mock can still not fire in the workload. Say which one you falsified, with the
  number, and retract the claim in the permanent record;
  a plausible-but-wrong explanation left standing costs the next session a day.
- Environment flags: presence-parsed variables are enabled by `=0`. Check `getenv(x) != nullptr` vs
  `strcmp(getenv(x),"1")==0` before tuning anything with `=0`.
- First run after a rebuild is not measurable (kernel-object cache).

## Deliverable

Per turn: prompt, reused, fresh, prefill ms, generated, finish. Plus one sentence naming the layer that broke, one
sentence naming what was ruled out, and the single cheapest next measurement.
