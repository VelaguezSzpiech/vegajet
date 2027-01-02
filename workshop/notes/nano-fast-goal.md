# GOAL: nano-fast, a separate 1–4 chat Mistral 5 Nano server on 3× MI50

Build and install `nano-fast` (Q8) and, if it passes, `nano-fast-turbo` (INT8 exchange). Then make both usable from every local harness. `nano-swarm` and `nano-swarm-turbo` must keep working unchanged.

| Active chats | Context each | Decode goal per chat: prose / code+math / edits (tok/s) |
|---|---|---|
| 1 | 1,048,576 | 220–280 / 300–380 / 400–500 |
| 2 | 1,048,576 | 190–240 / 240–300 / 300–400 |
| 4 | at least 262,144, up to 524,288 | 160–185 / 200 / 240–320 |

Context length must cost at most 5 % (definition in section 4). These are goals, not facts. Priority is C=1, then C=2, then C=4, then integration.

This file is the order. The owner has reopened Nano speed work for this lane only. Decide technical questions yourself and record them. Work through without menus.

## 1. Read first, once
1. `/srv/dev-bulk/builds/m5n/release/src/tools/m5n/HANDOFF.md` and `LEARNED.tsv` beside it (current truth and closed experiments)
2. `/srv/dev-bulk/builds/m5n/SWARM.md`, and `LEARNINGS.md` there for older dead ends
3. Skills in `$HOME/.agents/skills/`: `irongate-loop`, `hillclimb`, `mri-export`, `mi50-lead`, `agent-cli`, `nano-swarm`
4. `/etc/workstation/GPUQ.md` and `/etc/workstation/STORAGE.md`
5. Existing Nano MRI: `/srv/ai/mri-2026-12-27/nano/SUMMARY.md` and `config.json`

Then keep your own state in `HANDOFF.md` (under 600 words), `LEARNED.tsv` and `REQUIREMENTS.md` in the lane folder. After a context compaction, reread this file and those three, nothing else.

## 2. Starting facts, already checked on 2026-12-28
- **Base commit: `af2b8811` on `m5n/release`.** Commit `3254e2a4` is older and lacks `nano-delegate`. The engine code is `9dc55695`; the live builds are `release/work/n32sparse` and `n32sparse-i8`.
- **The live launchers run `release/src/tools/m5n/nano.py` from the checkout.** Hashing binaries alone does not protect `nano-swarm`. Never edit that checkout during engine work.
- **The two-stage index already exists.** `M5N_STACKED=1` scores one key per 8-token block, keeps 2,048 blocks, rescores up to 16,384 keys and selects 2,048. Every second sparse layer already reuses the previous selection. This is approximate: 11 of 320 next tokens differed from the exact index.
- At 1M the fixed 2,048 blocks cover 1.6 % of history, against 6.5 % at 250K. Recall at 1M is the open risk.
- Attention reads at most 2,048 positions and the recurrent state has a fixed size, so index scoring and selection are the main costs that grow with context. The model has no rotary positions (NoPE), so there is no RoPE overflow to audit.
- DERIVED: K8V4 rows plus index keys take 468 bytes per position and sparse layer. 2,097,152 positions need about 7.3 GiB per card, less than the ten slots use today (about 8.8).
- Prefill to 250K ran at 931–990 tok/s, so a cold 1M read takes about 18–19 minutes or more. A 1M snapshot is about 12 GB before deduplication (DERIVED).
- Largest one-chat gaps above the floor in the older r7 MRI, in µs per token: exchange + mixing 578, stage 1 + routing 459, index 412, attention + expert down 261, FFN down 230. Later releases changed several of these. Measure again before choosing.
- The engine verifies at most 30 rows per step.
- Suffix drafting was dropped for ten full lanes, where no rows were free. It is open for 1–4 chats.

## 3. Rails
**Isolation**
- New branch `m5n/fast` in worktree `/srv/dev/projects/m5n-fast`. Builds in `/srv/dev-bulk/builds/m5n/fast/`. The lane has its own engine, code objects, `nano.py`, launchers and session folders.
- Before any edit, write `PROTECTED.sha256` covering both live builds, `nano.py` and the modules it imports, the swarm launchers, `production/` settings and `wave/freq64.ids`. Exclude session data, which changes in use. Check it after every install and at the end.
- Section 7 may change only the shared client, Pi files and docs. Keep a backup of each.

**Hardware**
- GPU only through `gpuq run` with `--desc`, `--power-cap 175`, `--max-sec` and `--stop-on-disconnect`. 1140 MHz memory, at most 30.2 GiB per card, pause at 88/71 °C and resume at 78/64 °C, prefill at most 32 rows. Zero UE and DE.
- Normal jobs: at most 300 s. Fixture creation, batched waves, soak and final test: at most 1,800 s.
- Safety holds: follow the owner rule in `AGENTS.md`. Never delete a hold. A thermal trip or new memory error means stop and report.
- Never interrupt another session's job.

**Disk (tight today: `/srv/dev-bulk` 8.4 GB free, `/` 29 GB free)**
- Run `df` first. Downloads and snapshots go to `/srv/ai/work/nano-fast/`. Before each large write, confirm that at least 10 GB stays free on `/` and 5 GB on `/srv/dev-bulk`.
- If space is short, list what could go with sizes and ask the owner once. Continue with work that needs no space. Never delete files you did not create.
- Verify downloads by SHA-256, then move the drafter that wins to `/srv/ai/models/mistral/`.

## 4. How to measure
- **Speed law, used for every decision:** tok/s per chat = committed tokens per chat and round ÷ (draft time + verify time at M rows + host gap). For each goal, print the tokens per round it needs at the measured times. Work on the term that is furthest off.
- **Workloads:** unseen prose, new code/math, real multi-turn edits with tool results. 256 output tokens, greedy, first token excluded. Report median, slowest chat, visible tokens and tokens per round. Never score a repeated page or a 64-token run.
- **Context flatness:** same teacher-forced continuation and the same fixed M at 8K, 250K and 1M. Whole-step time may rise by at most 5 %. Report draft acceptance by context separately, because different text changes tok/s without any kernel getting slower.
- **One fixture:** build one non-repeating 1M document (under 10 % repeated 8-token sequences) with early, middle and late facts inside each prefix. Read it once in resumable segments and save snapshots at 8K, 250K and 1M. Follow `release/work/sprint/read1.log` to `read3.log`. For C=2 and C=4, copy the snapshot into private slots with different questions. State that this is one shared document.
- **Snapshots are bound to the build.** Settle the memory layout before the 1M read. Later kernel waves must keep that layout, and the loader must check layout and model instead of the kernel hash.
- **Quality:** teacher-forced check over 640 positions and the full vocabulary, extended to four lanes. Q8: at least 634/640 and mean KL below 0.005. Turbo: at least 630/640 and KL at most 0.005. Both: 3 of 3 facts in every active copy at 250K and at 1M. Compare the index with the exact index at 1M as well.
- **Drafting must not change answers.** Compare with raw decoding of the same build. If a run differs, show that it is the known near-tie behaviour across batch widths or treat it as a bug.

## 5. The fast loop
Codex runs this goal as the only integrator: it alone merges, submits three-card jobs and writes ledgers.

1. **MRI:** build with `M5N_TAGS`, trace whole steps, export with `mri-export` using the existing Nano `config.json` as template. Rank by gap above the floor.
2. **Look up** the idea in `LEARNED.tsv`, `LEARNINGS.md` and `irongate-loop/REFERENCE.md`. Skip it if it was closed under the same conditions.
3. **Prove on the CPU:** bit check, bounds, waits, then `/srv/dev/projects/irongate/sim/forecast PROBE ARGS` on a standalone HIP probe, current against new kernel. It does not model card-to-card exchange or host time. It rejects ideas and never accepts one.
4. **Sweep shapes offline:** a lane copy of `/srv/dev-bulk/vj-ds41-swarm/fast_lab/{autotune_hsaco.py,compile_hsaco.sh}` with `REPO` pointed at this worktree. The originals use DeepSeek headers. Use `--offline-only` first.
5. **Gate:** `tools/vj_strict_gate.py`. Streaming kernels at most 48 VGPR, others at most 64, no spills, no 32-bit multiply in hot loops.
6. **One-card screen** only for kernels worth at least 0.2 ms per step. Real captures, alternating arms, outputs compared.
7. **One three-card load per wave:** base and all candidates as runtime switches in one process, interleaved, winner repeated, combination measured. Collect smaller safe changes into this wave.
8. **Ledger:** drive waves with `$HOME/.agents/skills/hillclimb/scripts/climb.py` (`init`, `try`, `status`, `note`). Write its `--score` program once around the engine benchmark: one load, one JSON line per variant, metric ms per token, exit 75 if the queue is closed. Then leave it unchanged.
9. **Record** forecast beside measurement. Merge the winner, cancel jobs on the old base, take a new trace.

Notes:
- `loop.py` and `card.sh` belong to other engines. The `iron-rule` speed prover refuses Nano. Use its compiler gate as in `release/work/irgate.py`. Never edit sealed proof files.
- `gpuq-batch` does not work with this engine. Use several arms in one process.
- Up to three offline workers with separate files and briefs under 250 words: DeepSeek first, or `gpt-6.3-astra` through `pi` (skill `agent-cli`). Workers never use the cards. Do not run this goal as a second supervised lane.
- Independent review with `agent-audit-loop` before each install. Fix every P0 and P1.
- Keep Pi and the live server off during waves. While a job runs, prepare the next wave.
- Report broken tools with `hillclimb/scripts/maintain.py bug "..."` and continue.

**Closed, do not repeat:** W4 dense, paired K blocks, activation LDS staging, expert pruning, more than 40 BAR0 tiles, whole-layer mega kernels, low-rank draft head, draft-head training, standalone INT8 exchange, StrideKV, power above 175 W, prefill above 32 rows. Routing is **not** closed at low M.

## 6. Work order
### A. Working 1M server with today's kernels
1. Protect, check disk, create the worktree, reproduce the live Q8 build.
2. Replace ten fixed slots with one arena of 2,097,152 positions. Give each chat a base row and a capacity: 1×1M, 2×1M or 4×512K. Prefer contiguous ranges, or the HSA virtual memory already used in `m5n_hsa.hpp`, so kernels need no page table. Keep prefix sharing, copy-on-write and restore. Add paging inside kernels only if this fails.
3. Audit byte offsets, buffer sizes, 24-bit position masks and the last valid position at 1,048,576. Test one position past the end as a case that must fail.
4. Create the fixture. In as few loads as possible, measure C=1 and C=2 at 8K/250K/1M and C=4 at 8K/250K, plus verify times for M = 1, 2, 4, 6, 8, 12, 16, 20, 24 at 8K and 1M.

Milestone: correct recall at 1M and a baseline table. Commit.

### B. One chat (C=1)
Run these three in parallel offline and share the card waves:
1. **Index at 1M.** Compare exact, the current stacked index and larger block budgets. If recall fails, test min/max block bounds or a budget that grows with context. If time fails, shorten the scan and selection. Accept only 3/3 recall and the 5 % limit.
2. **Low-M verifier, M = 1–12.** Take the largest gaps from the new MRI: exchange + mixing, routing + stage 1, expert down, host gap.
3. **Drafts.** Decide offline before any engine port. Record target features once at 8K, 250K and 1M. For each drafter compute accepted tokens by depth, then the best speed from the measured verify times.
   - Built-in MTP, depth 1–7: the control.
   - `andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap`, only `eagle3_v10_crown.safetensors` (SHA-256 `760af9a92dc1ac49bbf34ac25b2d731f22c55d23125049b877b6d2e655bd19d3`). Smallest port, so test it first. Check tensor names and tap positions against the file.
   - `tlwu/NemoChonk-Nano-95B-A7B-DFlash2`, `model.safetensors` (SHA-256 `928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53`), as a chain and as trees within the row limit. Its taps are the normalized mixer **inputs** of layers 5, 21, 39, 57 and the final readout 72. It was trained on at most 32K tokens, so 1M acceptance is unknown.
   - Skip `UBTree`: its own model card shows no gain over DFlash2 with trees.
   - Port a drafter only if it is projected at least 8 % faster than the best alternative at C=1 or C=4, including its draft time and memory.
4. **Exact-match drafts from the chat's own text.** Per-chat CPU index over prompt and committed output, up to 12 tokens on a strong match, otherwise the neural draft. Start from `core/suffix_trie.cpp`. Miss cost below 50 µs. Prose must not get slower.
5. Choose draft depth each round from measured verify time and calibrated acceptance.

### C. Two chats, then four
1. C=2: two private 1M copies, both 3/3 recall, one draft batch for both, no jumps in verify time between M = 6 and 16. Slowest chat within 3 % of the median.
2. C=4: tune M = 12–24 and row allocation so that one uncertain chat does not slow the others. Test 4×250K and one growth to 512K.
3. Test the full INT8 exchange for Turbo at each width.
4. Choose the policy automatically from the number of active chats.
5. Soak 60 s per mode, then 5 minutes at C=4: no drift, no leaked memory, no thermal pause.

**Leave a phase** when its goals are met, or after two consecutive waves whose best confirmed gain is below 0.2 ms per step, with the next largest gap named. Then move on. Do not lower goals or call them met.

## 7. Integration (prepare offline during B and C, install after C)
1. Launchers `~/.local/bin/nano-fast` and `nano-fast-turbo`, same port 8137, one server at a time, `gpuq` handling as in `nano-swarm`, own session folders. Default lease 1,800 s. Because a cold 1M read uses most of that, print the estimated read time and refuse a read that cannot finish. A longer lease is the owner's decision.
2. `/v1/models` reports profile `fast` or `fast-turbo`, `lanes: 4`, and `context_limits` `{"1":1048576,"2":1048576,"4":262144}`. For three chats, choose and document one safe limit. Admission must never shrink or evict a running chat.
3. `nano-delegate` currently requires exactly 10 lanes and 250,880 positions. Add `--profile fast|fast-turbo`, read the limits from the server and refuse more than 4 tasks clearly. Keep `--turbo`, old commands and saved sessions working.
   **Merge, do not overwrite (2026-12-28, after `af2b8811`):** the live `nano_delegate.py`, `nano-budget.js`, `SWARM.md` and their tests in `release/src` now hold a fix for the thinking cap, commit cde60bf8 on `m5n/release` (16,384-token default, `--max-tokens` up to 65,536, a capped thought is closed and answered). Carry it into the new client and keep its tests.
4. Same support in `pi-swarm` (`nano_swarm` tool) and `pi-nano`, for the normal home and both Antigravity homes (`~/.agui/agui1/home`, `~/.agui/agui2/home`).
5. Tests: extend `test_m5n_delegate.py`, `test_m5n_nano.py` and `test_m5n_pi.mjs`. All old cases stay green.
6. Docs: `nano-swarm`, `agent-cli` and `vegajet` skills, `~/.agents/AGENTS.md`, `~/AI-MODELS.md`, `SWARM.md`. One rule everywhere: 1–4 fast or very long chats use `nano-fast`; 5–10 parallel chats use `nano-swarm`. Tested examples for `agy`, `agy1`, Pi, Codex, Claude Code, `dsh` and `prime-agent`. Gemini has no CLI here, so document the shell route only.

## 8. Reporting
One row per three-card wave:
`Wave | change | C1 8K/1M prose·code·edit | C2 med/min | C4 med/min | step growth 8K→max | tokens/round | draft ms | GiB | °C junction/HBM | top-1·KL·recall | KEEP/DROP`

Label every number MEASURED, DERIVED or ESTIMATE. Plain words for the owner, results first.

## 9. Finish
1. Final test on the installed server, in as few leases as needed: C=1 at 1M, C=2 at 2×1M, C=4 at 4×250K. Two turns through real Pi with 256 tokens each, cached read time (goal 180 ms at 250K), recall, temperatures, memory, pauses, UE/DE.
2. `nano-delegate --status` and runs with 1, 2 and 4 workers, the `nano_swarm` tool, skill discovery in `agy` and `agy1`.
3. `PROTECTED.sha256` passes. Start `nano-swarm` once and run one batch through the updated client.
4. Final audit ends with `VERDICT: PASS`. Commit locally, do not push. Update `HANDOFF.md`, `LEARNED.tsv` and `SWARM.md`. Stop your server and workers, confirm that you hold no cards.
5. Write `DONE` with the final table: each goal met or not met, with the measured number and the remaining bottleneck.

Mark the goal complete only when all five points have evidence. An unmet speed goal does not block completion if its phase ended by the rule in section 6. After that, stop: persistent mode is no reason to start new speed work.
