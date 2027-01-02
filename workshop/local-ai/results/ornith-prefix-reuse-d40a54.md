# Ornith real-use responsiveness: the prompt prefix is thrown away every turn (session d40a54, 2026-11-15)

Target: cut real-use **time to first token** and turn wall time in installed OMP at 22–30K occupied context.
This document records one finding, its evidence, and the A/B that **falsified** the first candidate fix (§5). GPU run:
`results/runs/20261115T2142Z-d40a54-ornith-prefix`.

## 1. What the numbers already said

In the real OMP session `20261115T2040Z-d40a54-ornith-omp-mtp-qual` (8 requests, 22–30K occupied context,
engine `strata-STAGELOG-ACT-13bd62a4`), the engine's own per-request lines were:

```
prompt 28162 tokens =     0 reused + 28162 read in 165309 ms (170.4 tok/s), ... (cancel)
prompt 31252 tokens = 31234 reused +    18 read in    300 ms ( 60.0 tok/s), ... (length)
prompt 29315 tokens =     0 reused + 29315 read in 176927 ms (165.7 tok/s), ... (stop)
prompt 29653 tokens = 29572 reused +    81 read in   1044 ms ( 77.6 tok/s), ... (stop)
prompt 32933 tokens =     0 reused + 32933 read in 209480 ms (157.2 tok/s), ... (stop)
prompt 33256 tokens =     0 reused + 33256 read in 211548 ms (157.2 tok/s), ... (stop)
prompt 35559 tokens = 33447 reused +  2112 read in  34744 ms ( 60.8 tok/s), ... (stop)
prompt 37134 tokens = 35708 reused +  1426 read in  15316 ms ( 93.1 tok/s), ... (cancel)
```

Four of eight requests re-read a 28–33K prompt from scratch: **814 s of prefill inside a 1,200 s session**, i.e.
the dominant real-use cost. My earlier v2 table recorded the same thing as `reuse 0` on requests 1 and 2 without
explaining it. Reuse, when it happens, is near-perfect (31,234 or 33,447 of 33k tokens) and the read costs 0.3–34 s
instead of 165–211 s. So this is not a gradual cache-efficiency issue: it is **all or nothing, and the "nothing"
case repeats**.

## 2. Why: the engine's match is all-or-nothing, and the client edits history in place

`src/qwen35/q36_engine.cu:5574` (`match_len`):

```cpp
const size_t L = ss.live.size();
if (L == 0 || L >= ids.size() || !std::equal(ss.live.begin(), ss.live.end(), ids.begin())) return 0;
```

The whole stored state must equal the new prompt's prefix, and the new prompt must be *longer*. Two distinct
failures follow, and they have different fixes:

**(a) A one-token edit anywhere in history costs the entire prefix.** The stored state is the token stream the engine
already processed; if the client sends different bytes for any earlier message, `std::equal` fails at that point and
`match_len` returns 0 — not "reuse up to the edit". The recurrent (SSM/conv) state genuinely cannot step back, so
this part is correct-by-construction; the lever is therefore to stop the client from rewriting the history it has
already sent.

**(b) OMP rewrites history every turn by design.** `compaction.supersedeReads` (client 18.19.0,
`@oh-my-pi/pi-coding-agent`, registered at `src/session/context-settings.ts:360`, **default `true`**, labelled
"Supersede Stale Reads … runs every turn") replaces an older `read` result with the exact placeholder
`SUPERSEDED_NOTICE = "[Superseded by a newer read of this file]"` (`@oh-my-pi/pi-agent-core/src/compaction/pruning.ts:118`,
driven from `src/session/session-maintenance.ts`), and `compaction.dropUseless` (default `true`) blanks results it
judges uneventful. A stale read is superseded as soon as the same file is read again, or as soon as a failed read is
followed by a successful one — which is precisely what a coding session does constantly.

## 3. Evidence, produced without a GPU

Method: `harnesses/mock-endpoint.py` is an OpenAI-compatible endpoint on the harness's hardcoded
`127.0.0.1:8101` that records every request body and can answer with a `read` tool call, so the real client produces
a real tool-result continuation in a real `createAgentSession` — no model, no GPU. Then the recorded bodies are
compared message by message.

```
default client settings         6 requests -> ['pure', 'pure', 'pure', 'rewrite@3', 'pure']
compaction.supersedeReads=false  6 requests -> ['pure', 'pure', 'pure', 'pure',     'pure']
```

The rewrite, verbatim from the two captured bodies (`req-004` vs `req-005`, message index 3):

```
-  {"role": "tool", "content": "Path 'tests/placement/test.cpp' not found",   "tool_call_id": "call_1"}
+  {"role": "tool", "content": "[Superseded by a newer read of this file]",    "tool_call_id": "call_1"}
```

That is a change at message 3 of 10 — thousands of tokens before the end — so with `match_len` as it is, the engine
must re-read everything after it. Raw bodies: `/tmp/omp-tools/bodies` (default) and `/tmp/omp-noprune/bodies`
(disabled); reproduce with the two commands in `NEXT_STEPS.md` of the qualification package, adding
`--tool-calls 3` to the mock.

**(c) A second, independent invalidator: a discarded truncated assistant turn.** Request 1→2 above: the stored state
after request 1 was 28,162 + 3,073 = 31,235 tokens, but request 2's prompt is 29,315 — 1,920 tokens shorter, and
29,315 − 28,162 = 1,153 is exactly the second instruction the driver adds. **Inference, not yet proven**: that
arithmetic is consistent with the client dropping the length-truncated (`finish_reason=length`) assistant turn and
appending only its next instruction, but the real run's request bodies were not captured, so the alternative (an
equally sized in-place edit) is not excluded. What *is* established is the consequence: the `L >= ids.size()` rule
returns 0 by construction, and 176 s of prefill is spent re-reading. This one is not fixable at the engine either (the state has
advanced past the prompt); it is fixed by not truncating — enough output budget that a turn finishes — and it is a
reason to size `max_tokens` against the thinking budget rather than the other way round.

## 4. The change

Client-side only; **no engine, no kernel, no config, no rebuild**:

| setting | default | for long-context sessions on this engine | why |
|---|---|---|---|
| `compaction.supersedeReads` | `true` | `false` | keeps the already-sent history byte-stable, so the engine can continue its live state |
| `compaction.dropUseless` | `true` | `false` | same, for blanked results |

Cost: stale read outputs stay in the context, so occupied context grows a little faster and a compaction happens
sooner. Benefit, if the mechanism is what §1–§3 say: every turn after the first processes a ~1–3K delta instead of
re-reading ~30K — a turn that costs 165–211 s of prefill collapses to a few seconds.

`harnesses/omp-qual.ts` now honours `OMP_NO_PRUNE=1`, which sets exactly these two keys, so the A/B is one variable:
both arms use the same engine process, the same config, the same binary, the same caps and the same task.

## 5. Measured on the GPU — the fix does NOT remove the re-read (falsified)

Run `results/runs/20261115T2142Z-d40a54-ornith-prefix`. One serve, one load, one binary
(`strata-STAGELOG-ACT-13bd62a4`), one config, **both arms at 100 W** (long-session policy; caps restored to 150 W
afterwards). Arm a = stock client, arm b = `OMP_NO_PRUNE=1`. Arm b was stopped after six turns once the decisive
turns had reproduced; the arms were never interleaved, so per-turn identity is the comparison.

| | arm a (prune ON) | arm b (prune OFF) |
|---|---|---|
| turns | 16 | 6 (stopped) |
| prompt tokens processed | 568,704 | 176,755 |
| reused | 501,238 (88.1 %) | 118,125 (66.8 %) |
| newly processed | 67,466 | 58,630 |
| engine prefill | 592.9 s | 438.6 s |
| decode | 26.52 t/s | 29.02 t/s (6 turns, lighter context) |
| turns that re-read from zero | 2 | 2 |
| client-observed TTFT | **not captured** | **not captured** |

The two arms are identical turn for turn, including the failure:

```
turn 1  28,167 =      0 reused + 28,167 read   206,313 / 206,520 ms   (cold start, legitimate)
turn 2  28,304 = 28,256 reused +     48 read       642 /     645 ms
turn 3  29,420 =      0 reused + 29,420 read   218,907 / 219,695 ms   <-- the collapse, in BOTH arms
turn 4  29,670 = 29,581 reused +     89 read     1,156 /   1,165 ms
turn 5  30,360 = 29,796 reused +    564 read     6,509 /   6,505 ms
turn 6  30,834 = 30,492 reused +    342 read     4,101 /   4,111 ms
```

**Conclusion: `compaction.supersedeReads`/`dropUseless` are NOT the cause of this re-read.** The switch was in
force — verified in code, not inferred: `Settings.isolated({'compaction.supersedeReads': false})` reads back
`false` while the default instance reads `true` — and the run is bit-for-bit unchanged. §1–§4's mechanism is real in
its own right (the mock rewrote a message and the switch stopped it), but it is not what produced the 219 s turn.

What the numbers do establish, and what they do not:
- The engine is not the problem. It reuses 88 % of everything it is given, at 28–43K context, in 0.6–31 s per turn.
- **2 of 16 turns cost 206–219 s**: the first (unavoidable cold start) and one mid-session turn that loses the whole
  prefix. That single turn is ~37 % of arm a's 592.9 s prefill.
- Labels: the fix reduces neither fresh tokens nor prefill time here; arm b's higher prefill tok/s (133.7 vs 113.8)
  is the *same* engine reading a *lighter* 6-turn window, not a faster engine. Both arms are 100 W.
- Task completion: **neither arm completed the coding task.** Both hit the harness's 16-request budget (`rc=1`,
  `OMP_REAL_CODING_EXERCISED` absent), so this run measures reuse and speed, not task success.

### The unresolved cause, narrowed

At turn 3 the stored state is 28,304 + 974 = 29,278 tokens; the new prompt is 29,420 and its first 29,278 tokens do
**not** equal the stored ones. The divergence is therefore inside the **974-token assistant turn that turn 2
generated** — the client sends it back differently from what the engine produced. A later 1,114-token turn (arm a,
turn 12→13) reused normally, so it is not simply "long turn". The two candidates left are (i) the client re-rendering
that turn's tool call (argument formatting) and (ii) the client dropping or altering part of the generated text.

Because the recurrent state cannot step back, the engine cannot reuse the 28,304-token prefix in front of the
divergence even though it matches perfectly. The only engine-side remedy is a state checkpoint (§8) or a second slot.

**Next action (bounded, and not a sweep):** capture the client body and the engine's own token ids at that one turn
boundary — a logging proxy plus the engine's ids for the turn-2 output — and diff them. One turn, one comparison,
no GPU sweep: everything but the engine's id dump can be prepared offline.


## 5b. Where the turn diverges — narrowed to the server side (one earlier claim retracted)

**Retracted:** the first version of this section said the difference was "one trailing whitespace token dropped by the
front end's detokenisation". The tokenizer counts that suggested it do not distinguish that from the alternative
below, and the client is now proven faithful in both directions. Treat the whitespace theory as unproven.

**What is proven, all offline and reproducible:**

1. **The client preserves the assistant text byte-for-byte, outbound and inbound.**
   - Outbound: replaying the recorded 3,641-character answer through `harnesses/mock-endpoint.py --text-file` and
     capturing the next request body gives a byte-identical assistant message (`served 3641 | resent 3641 |
     IDENTICAL: True`, message = `{role, content}`).
   - Inbound: serving the same answer **with a trailing newline** (3,642 chars) comes back in the client's next
     request with the newline intact (`served 3642 ends newline: True | client kept 3642 ends newline: True`).
   So OMP neither strips on receipt nor re-serialises before sending. Any whitespace loss happens **before** the client
   sees it, i.e. in the serve front end or the engine's token stream.
2. **The engine generated 974 tokens for that turn; the text the client received is 973 tokens.** With the model's own
   tokenizer (`tools/strata_tokenizer.py` + the pack's `vocab.json`/`merges.txt`/`token_type.json`):
   `as-sent 973`, `plus-newline 974`, `plus-space 974`. The model's `eos_token_id` **is** `<|im_end|>` (248046), and
   `<|endoftext|>` is a different id (248044) — so a stop-token identity mismatch is ruled out.
3. **The prompt arithmetic is consistent with either explanation**: turn 2's prompt 28,304 + 974 generated = 29,278
   stored; the next prompt 29,420 = 29,278 + 142 more. Whether the assistant's rendered form is 973 or 974 tokens
   cannot be read off these totals.

**Settled from the run's own log: the front end received 974 tokens too.** `serve.log:74` says
`[strata] done: 974 tokens in 34 s ... (stop)` for that turn, identical to the engine's `974 generated`. So the front
end received every token; the received text is however 973 tokens, i.e. **the 974th token contributed no text** — it is
the `<|im_end|>` stop token (248046), correctly not emitted as content. Candidate (a), a dropped whitespace token, is
therefore **dead**, and no patch of the reply assembly would have changed anything.

That leaves the divergence earlier in the 29,277-token state (`prompt + generated − 1`, the engine keeps one fewer token
than it reports — turns 1→2 show the same arithmetic: 28,167 + 90 − 1 = 28,256 reused). Two candidates remain, and one
measurement separates them:
- (a) the engine's 974th token is a whitespace token and the front end drops it while assembling the reply — then the
  rendered assistant turn is 973 tokens and the state's last token never reappears;
- (b) the 974th token is the `<|im_end|>` stop token and it *is* rendered, in which case the divergence is not at the
  end of the assistant turn at all and must be found elsewhere in the 29,278-token prefix.

**The separating measurement:** log the last 3 ids the front end receives for a reply (one `print` in the stream
handler, or `[strata] raw: …` which already exists behind a flag at `serve/server.py:5919`) and the first 3 ids of the
next prompt. One short turn, not a sweep; everything else is prepared.

**Why the whitespace theory was attractive:** a tool-call turn replays through the template's structural form and
keeps matching (turns 4–6, 12→13 above), while text-ending turns are the ones that die. That asymmetry is still the
strongest clue, but it does not by itself prove a whitespace token was dropped.


## 5c. The ids, captured: the front end strips the thinking block (measured)

One instrumented turn (run `results/runs/20261115T2227Z-d40a54-ids-probe3`, 96 s window, plain-text question, no tools),
with `STRATA_IDS_LOG=1` dumping the reply ids and the next prompt's ids from `serve/server.py` itself.

```
reply      (22 ids): 760, 1156, 16561, 364, 2250, 5839, 25303, 13, 8722, 4087, 13, 198, 248069, 271,
                     5844, 11, 13358, 11, 321, 6105, 13, 248046
prompt     (49 ids): <26-token system+user prefix> 5844, 11, 13358, 11, 321, 6105, 13, 248046 198 ...
```

Decoded with the model's own tokenizer:

```
generated : '[quote removed]'
in prompt : ' Red, yellow, and blue.'
```

**The engine generated a thinking block; the front end removes it before the reply reaches the client; the engine's
stored state keeps those ids.** So the next prompt's stream differs from the stored stream at the *first* content token
(`760` vs `5844` at the assistant boundary) and `match_len` — all-or-nothing, no rewind — returns 0. The 25–30K prefix
is then re-read.

Ruled out in the same measurement: BPE non-canonicality (re-encoding the generated text gives the same 21 ids), a
dropped trailing whitespace token (the front end counted all 974 tokens), and any client-side alteration (byte-identical
both ways).

**Caveat, stated rather than glossed:** this probe client sent no `reasoning_effort`, so thinking was ON for that turn.
OMP sends `reasoning_effort:"minimal"` → `{"enable_thinking": false}` (`serve/frontend.py:133-169`), so a real OMP turn
should have no thinking block. The mechanism is proven; pinning the real 219 s turn to it needs the same dump from an
OMP request — one short window (`gpuq run`), not a sweep.

**Implication for the fix:** the cheap repair is front-end side — do not remove from the served reply what the engine
keeps in its state (or keep the state consistent with what was served). Engine-side, only a checkpoint or a second slot
helps once a suffix has diverged.


## 5d. Correction: with OMP's own settings, both short and long replies round-trip perfectly

Two further windows (gpuq, 100 W, ~90 s each) tested the reply side directly, with the client sending
`reasoning_effort:"minimal"` — the setting OMP uses.

| probe | reply | next prompt | result |
|---|---|---|---|
| short answer | 8 ids `5844,11,6105,11,321,13358,13,248046` | 51 ids | **match 8 at offset 24 — full match** |
| 454-token markdown answer | 454 ids `40,4021,1103,220,...` | 510 ids | **match 454 at offset 37 — full match** |
| **tool-call turn** (`tools` array, `read` call, `tool` result) | 43 ids `40,3172,1301,421,...` | 421 ids | **match 43 at offset 303 — full match** |

So a plain-text reply — short *or* long, markdown, em dashes, bullets — is re-sent token-identically when thinking is
off. **The reply is not the cause in a real OMP session.**

This also invalidates the thinking-block explanation as the cause of the real 219 s turn: the A/B run's own `serve.log`
contains **zero** `thinking` lines, i.e. thinking was off there too. The thinking strip is real and reproducible
(section 5c) but it only bites when a client leaves thinking on — my first probe did, by omitting `reasoning_effort`.

The tool-call boundary is now excluded too: a real `tools` array, a `read` call and a `tool` result round-trip fully
(43 ids, match at offset 303 of a 421-id prompt). So **every message structure I can construct at small scale
round-trips**, and the remaining difference from the real failing turn is *scale and real content*: a 28-30K prompt,
many turns, and multi-thousand-token file reads as tool results.

The decisive test is therefore the real client path — `harnesses/omp-qual.ts` against the engine with the id dump on —
because only that reproduces the failure. One window, small context, and the same `run/ids-turn-diff.py` comparison.


## 5e. Root cause found: the model's own output is not the canonical tokenization of its text

The real-OMP run (pre-reboot, `results/runs/20261115T2308Z-d40a54-ids-omp`) captured the failing boundary. The stored
state was the previous prompt plus an 85-id reply; the next prompt was 29,767 ids.

```
OLD  first divergence at state index 28,388  (28,321 + 67 inside the reply)
     engine token 28   vs   prompt token 20741
     engine '
<parameter=i>'   vs   prompt '
<parameter=i>'
     match_len -> 0        fresh read 29,767 tokens
```

The text is identical. The ids are not: the model emitted the tool-call parameter `<parameter=i>` as
`
 < parameter = i >` (ids 198, 27, 15704, **28**, **72**, 29), while re-tokenizing the rendered prompt merges `=`
and `i` into the single id **20741** (`"=i"`). One merge token, and because `match_len` requires the *entire* stored
sequence and the recurrent state cannot rewind, the whole 28–30K prefix is discarded — 219 s. The same pattern appears
again at reply 3, so it is systematic, not a one-off.

This explains every earlier observation that looked inconsistent: plain-text replies round-trip (their splits are
canonical, §5d), a synthetic canonical-JSON tool call round-trips, and the turns that died are the ones whose generated
text contains a construct the tokenizer would merge differently — Qwen's `<parameter=…>` tool syntax above all.

### The fix and its offline proof

Keep the ids the engine generated instead of re-deriving them from text. `KeepIds` (prototype, `STRATA_KEEP_IDS=1`,
default **off**) records `(prompt text, prompt ids)` and `(reply text, reply ids)` and, when the next rendered prompt is
exactly `prompt_text + reply_text + suffix`, returns `prompt_ids + reply_ids + encode(suffix)`. Anything unexpected
falls back to today's behaviour.

Verified offline on that exact case (`run/test_keep_ids.py`):

```
OLD path : divergence at state index 28,388;  match_len -> 0      (fresh read 29,767 tokens)
NEW path : spliced prompt 29,768 ids;         match_len -> 28,406 (fresh read  1,362 tokens)

VERDICT: reuse 0 -> 28,406 tokens; fresh 29,767 -> 1,362
```

At the measured 150–170 tok/s prefill that is ~219 s turned into ~9 s for the same turn, with the same prompt text and
the same model output — no quality change, because only the tokenization of already-generated text is preserved.

Status: prototype implemented in `serve/server.py` (default off, syntax-checked, fallback on any mismatch) and
verified offline against the saved ids. **NOT verified end-to-end on the GPU**: that needs one window with
`STRATA_KEEP_IDS=1` and a second turn whose reply contains a tool call, checking that the engine reports reuse equal to
the previous state and that the reply is unchanged (parity check on the same prompt).


## 5f. Where Ornith's decode time is NOT going (measured), and the four remaining structure facts

Run `results/runs/20261115T2354Z-d40a54-q1-q4` (two arms, matched prompts, `--mtp 0`, one load each, 100 W).

### The flag bundle is a small win, not a regression

| prompt | mtp0 **with** the six flags | mtp0 **without** |
|---|---|---|
| 28,167 (cold) | **29.8 t/s** | 28.3 t/s |
| 28,323 | 29.9 | 28.3 |
| 29,060 | 29.7 | 28.2 |
| 29,514 | 29.7 | 28.1 |
| 31,891 | 28.0 | 26.6 |

+0.7…+1.6 t/s, prefill unchanged (138.0 vs 136.6 tok/s). So the 29.8 → 18.8 t/s drop is **entirely `--mtp 3`**, and the
flag bundle (HIP_PROMPT_F16, MTP_DEVICE_CHAIN, Q6_PACKED, MOE_OUT_4K, EXP_MODE=8, SWIGLU_FUSED — all present in the
tested binary) is worth keeping.

### Expert spilling is not happening, and the allocator is honest

```
residency: card0 expert_bytes=20,777,984,000 slots=256/256 every_layer device_used=29,699,866,624 free=4,643,094,528 CPU_experts=0
residency: card1 expert_bytes=20,474,703,872 slots=256/256 every_layer device_used=29,326,573,568 free=5,016,387,584 CPU_experts=0
sysfs peak (same run):           card0 27.78 GiB        card1 27.43 GiB
```

Engine accounting and `mem_info_vram_used` agree within 0.12 GiB, GTT stays flat at ~16 MB on both cards, and every
expert is resident. Any theory that prices host→device expert traffic during decode is pricing a machine we are not
running. KV is allocated for the full 262,144 cells at load (fixed pool, `--kv-grow` is the opt-in alternative), which
leaves 4.3/4.7 GiB headroom rather than a spill.

### Model geometry (read from the GGUF, not assumed)

```
block_count 49 (48 trunk + blk.48 = MTP block)   embedding 3072
vocab 248,320   output.weight Q6_K [3072, 248320] ≈ 762.8M params ≈ 0.63 GB read per token
expert_count 256, top-8   head_count_kv 2, key/value 256
blk.48.ffn_gate_exps Q4_K [3072,1024,256]      <- the "draft head" is a FULL 256-expert MoE block
```

That is the MTP tax in one line: three draft steps each run a whole MoE block plus the 0.63 GB head, and then a
four-row verify sweep runs all 49 blocks. At 110 ms/window versus 33.5 ms/token, the draft chain is structurally
heavy — it is not a lightweight projection head.

### Sampling on the host costs a per-token readback even with no MTP

```cpp
int greedy() { cudaMemcpyAsync(hpin + 2, pick, 4, D2H); cudaStreamSynchronize(st); return hpin[2]; }   // 4 bytes
void host_logits(out) { out.resize(n_vocab); cudaMemcpyAsync(out.data(), logits, out.size()*4, D2H);  // 993,280 bytes
                        cudaStreamSynchronize(st); }                                                  // into pageable memory
```

With `temperature > 0` the decode loop calls `host_logits()` **every emitted token** and then runs softmax/top-k over
248,320 floats on one core — 248,320× the bytes of the greedy path, through a pageable buffer, plus the CPU work. Our
"29.8 t/s baseline" therefore already contains host sampling; a greedy arm is the true `--mtp 0` ceiling. The obvious
fix is a device-side top-K (K≈64) and a 512-byte readback — the same shape llama.cpp uses — with the caveat that it
samples the renormalised shortlist rather than the exact tail.

### The 32K cliff is the attention bucket ladder, and it costs up to 2× everywhere

`attention_policy::graph_chunks` starts at 32 chunks (8,192 cells) and **doubles**, capped at `ceil(context/256)`:

```
p0 ≤ 32,760 → 128 chunks → 32,768 cells
p0 = 32,769 → 256 chunks → 65,536 cells   (2× the scheduled attention work for one extra token)
… 262,144 → 1024 chunks → 262,144 cells   (so at ~131K you already pay the full 262K cells)
```

Measured as a step: 29.7 t/s at 29.5K, 28.0 t/s the moment prompt+reply crosses 32,768. A ×1.25 ratchet (or rounding
`needed` up to a multiple of 8–16 chunks) removes the penalty at every doubling point without touching a kernel.

### 36 of 48 layers are unfused recurrent layers

Per recurrent layer the decode path issues `k_norm` → in_proj GEMV → `k_conv_seq` → `k_gdn_seq` → `k_gdn_norm` →
out_proj: **~6 launches × 36 layers ≈ 216 launches per token**, with intermediates landing in HBM between them. The
count is from the source; the *cost* is what the pending `rocprofv3` pass will name.

## 6. What this is not

- Not a claim that the engine's cache is "broken": `match_len` is the correct semantic for a recurrent hybrid, and
  when the client hands it a stable prefix it reuses 99.9 % of it (31,234 of 31,252; 33,447 of 35,559).
- Not a substitute for the 65 t/s decode question, which stays OPEN. This work targets TTFT and turn wall time, which
  is where a real session actually spends its time at 22–30K context.
- Not a general recommendation for every client: a client that re-renders history (or a hosted API with its own
  prompt cache) has different trade-offs. It is the right default for *this* engine on *this* box.

## 7. Priority B (repeated per-pass setup): static read, no evidence-backed gap yet

Done off-GPU on `src/qwen35/q36_engine.cu` @ `9fb41eff`, so the next session does not re-read it:

- **Allocations are lazy, not per pass.** The 38 `cudaMalloc`/`cudaHostAlloc` calls are in load/scratch setup, mostly
  behind `if (!vbuf)`-style guards; none is inside `forward()`, `forward_stage0/1` or `forward_mtp`.
- **Graphs are already reused and bucketed** (`STRATA_Q36_ATTN_GRAPH_BUCKETS`, `stage_graph`, `graph_run` with no
  silent fallback); the bucket ladder is what turned 1,024 scheduled chunks into 128 in the v2 run.
- **Per-pass clears that exist are small or conditional**: `rcnt` (`n_expert × 4` ≈ 12 KB) per routed pass, and the
  staging-borrow clears (`stage[]`, `L.blobs`) only when `T > hybrid_t && use_mmq`, i.e. prefill-sized windows.
- **The one per-token host round trip is `E.host_logits(lg)`** — the full vocabulary (~600 KB) device→host plus the
  implicit sync, once per emitted token, because sampling runs on the CPU. At 30 t/s that is ~18 MB/s and ~20 µs of
  PCIe time: real but an order of magnitude below the 30 ms token, so it is *not* the bottleneck and not worth a
  kernel-sampling change before the decode-attention cost is addressed.
- Rebuild per call: `std::vector<int> seq` plus the `stream_seq = seq` copy inside `stream_begin` — an O(layers) host
  rebuild per forward; measurable only if a profile says so, and it is not in the per-token path for a layer-split
  build with `T = 1` (the `main_hybrid && T > hybrid_t` branch is skipped).

Verdict: **no evidence-backed B change yet.** A per-pass profile of the verify window (not the prompt window) is the
prerequisite, and it needs a short GPU trace, not a guess.

## Appendix — flag parse semantics in the tested binary (source `9fb41eff`, binary `13bd62a4`)

Checked so that a later session does not have to re-derive which variables are value-parsed and which are
presence-parsed (a presence-parsed variable is **enabled by `=0`**):

| variable | test in source | `=0` means |
|---|---|---|
| `STRATA_Q36_MOE_OUT_4K` | `q36_engine.cu:2465` `std::getenv(...) != nullptr` | **still ENABLED** — unset it, do not set 0 |
| `STRATA_EXP_MODE` | `iq_kernels.cu:6248` value (`atoi`), but `:6290` `getenv(...) != nullptr` | presence changes a decision even with value 0 — unset, not 0 |
| `STRATA_Q36_GQA_ORDERED` | `attention_ordered.cuh:13` `strcmp(v,"1")==0` | off |
| `STRATA_Q36_ATTN_GRAPH_BUCKETS` | `attention_policy.hpp:16` `strcmp(v,"1")==0` | off |
| `STRATA_Q36_MTP_SAMPLED` | `decode_policy.hpp:16` `enabled_exactly` (`"1"`) | off |
| `STRATA_Q36_SPLIT_MMQ` | `q36_engine.cu:1921` `atoi != 0` | off |
| `STRATA_Q36_PREFILL_PIPE` | `q36_engine.cu:3786` `atoi != 0` | off |
| `STRATA_DENSE_MMQ` | `prefill/gemm.cu:1285` `e[0]=='1'` | off |

Binary identity re-verified this session: `run/immutable-binaries/strata-STAGELOG-ACT-13bd62a4`,
sha256 `13bd62a421bc9bc959b5304a3f902f40c81a85de47b2323d3eb813f4746c07bc`; `strings` carries
`GQA_ORDERED`×3, `MOE_OUT_4K`×3, `MTP_SAMPLED`×6, `s-chunk-begin`×1, i.e. the intended patches are in the executable.

## 8. The next lever if the client-side fix is not enough: a second conversation slot

Even with pruning off, two situations still force a from-zero read: a discarded length-truncated assistant turn
(§3c), and two interleaved conversations in one engine slot (the engine's `n_sess` defaults to 1). The engine already
supports more (`--batch`/parallel → `n_sess`, `copy_session`, `pick_session`), and the serve front end knows the count
(`--conversation-cache-slots`, `serve/server.py:847`) and can even pre-read a waiting request's prompt into a free
slot (`BCO` admission, `serve/server.py:341-343`).

Prerequisites, from the source rather than from optimism:
- VRAM: `Engine::init` computes per-slot KV as `n_head_kv*head_dim*2*2*ctx*n_attn` plus the recurrent state and
  refuses to start if `per*n_sess + 1 GiB > free` (`q36_engine.cu:2030-2048`). At `--max-context 262144` with the
  experts resident, a second slot is unlikely to fit; the test would be at a shorter context.
- Speed: `attn_graph_buckets` requires `n_sess == 1` (`q36_engine.cu:4055`) and so does the MTP fast path
  (`:4282`), so a second slot trades measured decode time for prefill reuse. That trade is only worth testing after
  the client-side fix has been measured, because it is strictly more expensive than the fix.
