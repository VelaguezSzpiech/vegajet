# Qwen4-35B-A3B on 3x MI50: shared brief for the race (2026-12-22)

## Goal (owner)
Highest possible decode and prefill speed, raw and with speculation (built-in MTP), for one chat and ESPECIALLY for many chats at once.
A NEW engine, written from scratch. The old Qwen engine (qwen4exp: models/qwen4exp, vj_qwen4exp.hip, vm_*_qwen4exp) is dropped by the owner:
do not reuse, port or read it for design. Reference for the maths: llama.cpp qwen4exp.cpp and the official checkpoint.
Correct output first. No intelligence loss beyond the chosen quant. Label every number MEASURED or FORECAST.

## Lanes (all race for the same goal, independent designs)
claude/, astra/, neon/ under /srv/dev/projects/qwen4-race. Each: src (own git worktree, branch qwen4/<lane>), work (builds, logs, NOTES.md, STATUS).
Write only in your own lane. Reading other lanes' NOTES.md is allowed. Commit small on your own branch. Never push or merge.
Base commit 43e5fa6 (m5n/batch): its Mistral 5 Nano engine is the best working example on these cards (raw 207, MTP ~258, prefill ~1,100 tok/s, measured).
Model-neutral and reusable: tools/m5n/m5n_hsa.hpp, m5n_heat.hpp (mandatory), m5n_lane_sched.hpp, emu.hpp (CPU emulator), ops/kernels/m5n exchange and GEMV kernels.
Its --lanes mode is measured correct only on a 6-layer test model.

## Model facts (read from the official repo, revision c93e56b88723044caa5fb44d752795e41f7a0cc8, Apache 2.0)
Metadata: claude/work/meta/{config.json,bf16_tensors.json,qwen4exp.cpp,delta-net-base.cpp}
- d 2048, 40 layers: pattern 3x linear attention (gated DeltaNet: 16 qk heads, 32 v heads, head 128, conv 4) then 1x full attention
  (16 Q heads x 256 with output gate, 2 KV heads, block-sparse indexer 4x128, ratio 4, budget 2048). 30 linear + 10 full.
- Residual: 4 hyper-connection streams (8192 wide), low-rank 256 mixers (down 256x8192, up 8192x256) before EACH mixer and EACH FFN, 80 sites + final.
- MoE in all 40 layers: 256 experts, top 8, FF 512 (gate+up 1024x2048, down 2048x512), one shared expert FF 512 with scalar gate.
- n-gram embedding (PLE) at layer 2 only: 160M rows x 128, 16 lookups per token. 41 GB in BF16; belongs in host RAM or on disk, not on the cards.
- MTP: 1 block (full attention + own 256 experts), chained for depth > 1. Vocab 248320, untied head.
- Parameters read per token: experts 1.007 G + linear attention 1.01 G + head 0.51 G + hyper-connections 0.34 G + full attention 0.29 G
  + shared 0.13 G + router 0.02 G = about 3.30 G. Only 30% of it is experts, so the format of the DENSE part matters more than usual.

## Derived budget (FORECAST, check it yourself)
- TP=3, 3.30 G parameters at ~1 byte dense / ~0.53 byte expert: about 1.0 GB per card per token, 1.2 ms at 840 GB/s. The rest of a raw step is launches
  (~4 us each) and exchanges (12.8 us measured for DS41 at one row, two or more per layer = 1 ms+). Raw speed is a LATENCY problem here.
- The whole model at that format is about 21-22 GB: it FITS ON ONE CARD. For many chats, three independent copies (one per card) need no exchange at all.
  Per card with 8 chats: about 2.4 GB dense once + about 8x 0.5 GB experts = 6.5 GB, 8-9 ms per step: roughly 900 tok/s per card, 2,700 on three.
  Exchanges with many rows are expensive (DS41: 111 us at 12 rows), so test copies against TP=3 and against a layer pipeline.
- Suggested design axis: ONE engine with ranks = 1 or 3. Disagree if your maths says so.

## Numbers to beat (old engine, MEASURED): raw 99.6-104, MTP 167 (178 best), prefill 924 at 512 tokens, llama.cpp 3 workers with 6 chats 203 total.
Targets, not promises: raw 300+, MTP 400+, prefill 3,000+, multi-stream 2,000+ total.

## Known wins and dead ends on these cards: read /srv/dev-bulk/builds/m5n/LEARNINGS.md and COMMON.md (from UPDATE 16 on), and
docs/kb/MEASURED_LESSONS.md in your worktree. Kernel code in card memory was DeepSeek's largest win (15.7 -> 10.2 ms, measured by that session).

## Iron Rule
Prove before building, gate the .hsaco after compiling: gate/math_engine/iron-rule (copy with Qwen4 being added; read only for racers).
Skill: .agents/skills/vegajet-iron-rule/SKILL.md. PROVED does not mean faster; only the cards decide.

## GPU and machine rules (four other sessions share the cards)
- GPU only through: /srv/dev/projects/qwen4-race/gq3.sh q4-<lane>-<what> MAXSEC CMD   (three cards, one shared lock; at most 300 s, aim for 60-120 s).
  One-card tests: gpuq run --cards 1 --wait 600 --max-sec 120 --purpose q4-<lane>-<what> -- CMD. At most one waiting job per lane.
- Every program that computes on a card must have the heat guard (m5n_heat.hpp, 82 C junction / 69 C HBM).
- Never clear holds, reset devices, reboot, change clocks, or stop processes you did not start. A hold: write it in NOTES.md and go on with CPU work.
- No sustained reads from $MNT/ai-active or /srv/ai/hot while a gpuq job is reserved or running. Builds -j4, nice 19. Ask the coordinator (NOTES.md) before a
  CPU job above 10 GB RAM. Free space is short: build trees stay in your lane; no model copies.
- No downloads, no web posts, no personal data in prompts.
- Kernels pass tools/vj_strict_gate.py before they touch a card.

## Fair comparison
Same weights, same prompts, same token ids, base/candidate/base in one window. Report: raw, MTP, prefill (512 / 2048 / 8000), 4 / 8 / 16 / 24 chats
(per chat and total). Output of every fast path must equal its own plain greedy path; the plain path is checked against the CPU reference.

## UPDATE 1 (coordinator, from a read-only survey of the reference code and past logs)
- CORRECTION: the n-gram (PLE) block sits in layer index 1 (tensor name layers.1.ple; config's "2" counts from 1), before that layer's first mixer.
- Final mixer = output norm. MTP reads the 8192-wide residual BEFORE the final mixer; at depth 2+ it reads its own output residual. Head is shared.
- Router: softmax over ALL 256, top 8, renormalised to sum 1. GDN output uses the UPDATED state, scale 1/sqrt(128), output gate is SIGMOID.
- Indexer: up to 512 complete blocks (2051 visible tokens) it equals dense causal attention; raw and pooled keys must still be cached from token 0.
- Per chat: 60 MiB GDN state (fp32) + ~2.8 MiB conv history + 20 KiB KV per token (fp16). MTP needs exact rollback of GDN, conv and PLE history.
- PLE hash: uint64; an EOS or missing predecessor turns that slot and all older ones into EOS. Dilation 3, history 9.
- Numbers to beat, corrected: raw ~127 tok/s best short run (99.6-104 documented); MTP ~150 over a whole run (167 was a 64-token profiler run; "178" was a
  projection, never measured); prefill 924; multi-stream 203 total.
- SAFETY: no prefill chunk of 64 rows or more on the cards until the owner clears it (card 45 had memory errors after such a run). At most ~100 s continuous load.
- Dead ends measured on this model: norm+quantise fused into the HC down product (-15%), two rows per wave on dense GEMVs (-10%), GDN recurrence split over
  8 workgroups per head (wrong output), fixed MTP depth 2 (-7.5%), replaying the step list in a persistent kernel (67 vs 87).
- Wins: merged launches per stage; one-row templates that free registers; wide loads before the first wait; argmax over 64 workgroups; GEMV output pushed
  straight into the exchange; n-gram rows kept in RAM.

## UPDATE 2 (22 December): weights chosen, download running

- Everyone uses **unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL, revision 3260a77d6f04** (7 December MTP weights included) and its **Q8_0 n-gram table** (host RAM).
- During the download: `/srv/ai/work/Qwen4-35B-A3B-UD-Q4_K_XL/`. After sha256 passes it moves to `/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/`. Wait for `SHA256SUMS` in the final folder. Do not download your own copy (disk space).
- Reported by the research agent from file headers, not measured: experts are a mix of Q4_K, Q5_K and Q6_K; about 3.1 GB read per token, 2.44 GB of it dense layers and output head; about 16 GB per step at 32 streams.
- Any other weight format needs a quality check against these weights before its speed counts.
- New CPU reference (numpy, no old engine code): `claude/src/tools/qwen4/q4_ref.py`. Its self-test covers chunking, rollback and draft consistency on random weights; it is NOT yet checked against llama.cpp or real weights.

## UPDATE 3 (22 December): weight conventions checked against the official checkpoint

`claude/src/tools/qwen4/check_source.py` compared 32 sampled tensors of the chosen GGUF with the official BF16 values; all agree within quantisation error. Decoders for Q4_K, Q5_K, Q6_K, Q8_0 and IQ4_NL equal ggml bit for bit.

- GGUF gammas are stored as 1 + w for every norm EXCEPT `ssm_norm` (raw). `ssm_a` = -exp(A_log).
- GGUF value heads are tiled: V head h reads K head h % 16. The official checkpoint groups them: h // 2.
- `gate_up_proj` = gate rows first, then up. `ssm_beta_alpha` = 32 beta rows, then 32 alpha rows. `hc_*_down_inject` = 256 down rows, then 4 inject rows.
- `nextn.eh_proj` columns = [embedding 2048 | hidden 2048].
- Dense matrices are Q8_0 (32 int8 + fp16 scale); the head is Q6_K; `ple_key`, `ple_value` and the indexer projections are BF16.
- Not checked yet: whole-model logits against llama.cpp (waits for the download).

## UPDATE 4 (22 December, 10:35): no lane waits for the gate or the weights

- The Qwen4 Iron Rule entry is being built. Until it is there: write kernels and the engine, compile, pass `tools/vj_strict_gate.py`, and test on the CPU emulator (`tools/m5n/emu.hpp`) with random weights. Only GPU runs and speed claims wait for the proof.
- The weights arrive in about 40 minutes (disk, not a blocker for the above). BLOCKED is only for something no other piece of work can go around.
- Tensor names, shapes, types and offsets of the final GGUF are already known: `python3 claude/src/tools/qwen4/q4_gguf.py claude/work/meta/q4head.bin` (the first 40 MB of the file).

## UPDATE 5 (22 December, 10:45): final place of the weights

The owner approved keeping this model on the SK hynix NVMe: `/srv/dev/ai-models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/`. Use the link `/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/`; it appears only after the copy is verified (about 11:25). Files: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`, `Qwen4-35B-A3B-engram-Q8_0.gguf_file`, `SHA256SUMS`. Do not read the partial files in `/srv/ai/work`.

## UPDATE 6 (22 December, 11:00): GPU queue etiquette, no exceptions

- Every GPU job of every lane goes through `/srv/dev/projects/qwen4-race/gq3.sh PURPOSE MAXSEC CMD`. One card: `CARDS=0 gq3.sh ...`. Do not call `gpuq run` yourself. The script waits until the queue has been quiet for 18 s (at most 10 minutes) and runs one Qwen4 job at a time.
- Exit 75 = `GPU_PAUSE` is set (the DeepSeek session goes first). Go on with CPU work and try later.
- CPU jobs stay below 10 GB of anonymous memory; the PC has 62 GB and other engines need 40 to load. Memory-mapped model files are fine.

## UPDATE 7 (22 December, 11:00): automatic freeze

`freeze.py` stops compilers, python and test programs of this folder while another session's job holds the cards, and continues them afterwards. A test that seems to hang is frozen, not broken: give tests generous time limits, do not send SIGCONT.

## UPDATE 8 (22 December, 11:20): weights are there, first card runs allowed

- Weights: `/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/` (SHA256SUMS present, verified).
- The Iron Rule has sealed Qwen4 specs (`qwen4_35b_a3b_udq4kxl_replica`, `..._tp3`) but no measured baseline, so `inspect` answers exit 3 ("wrong baseline role"). That baseline can only come from a card. Therefore each lane may do its FIRST card runs as measurements once (a) every kernel passes the strict gate, (b) its emulator tests pass, and (c) at least one layer on the real weights agrees with a CPU reference. Speed proposals after that go through `prove` as usual.
- Start with one card (`CARDS=0 gq3.sh ...`), at most 120 s, output checked against the plain greedy path. GPU_PAUSE is gone.
- Reference on the CPU: `claude/src/tools/qwen4/q4_ref.py`, layer 0 and head agree with my kernels on the real weights. llama.cpp comparison is running.

## UPDATE 9 (22 December, 11:28): separate cores instead of a full freeze

`freeze.py` now pins every compiler, test and python process of this folder to CPUs 8-11 and 20-23 (nice 19) and stops them only while a DeepSeek timing job (dfly2-engine, dspark, w22) holds the cards. Do not use polite.sh on top; it freezes for every job. Use at most 8 threads, stay below 10 GB of memory, no reads from $MNT/ai-active while a DeepSeek job runs.

UPDATE 10 (2026-12-22 11:55, GPU blocks agreed between the sessions): our three small one-card jobs may run until 12:05. Then
DeepSeek (up to 40 min) and Nano (up to 20 min) have the cards; GPU_PAUSE exists during that time and gq3.sh exits with 75.
Do not wait or retry in a loop: do CPU work (emulator, strict gate, gate forecasts). The pause file is removed when our block starts.
Target from the owner: at least 250 tok/s raw for a single chat. That needs all three cards (tensor split); 4.0 ms per token.

UPDATE 11 (2026-12-22, new orders from the owner; they replace older targets):
1. Single chat, all three cards: at least 250 tok/s RAW (4.0 ms per token). Then the best MTP and the best prefill, single and multi-stream.
2. Every lane derives its own route with the Iron Rule (gate/math_engine: inspect, what-if, compose, sim; read-only for you, write specs
   and results into your own lane) and writes it to <lane>/PLAN250.md: bytes per card, launches on the critical path, exchanges, time per
   launch with its source (MEASURED / DERIVED / ESTIMATE), the forecast for raw, MTP and prefill, and what would refute it.
3. Then build it: emulator, strict gate, one real layer, and only then a short card job through gq3.sh (GPU_PAUSE still applies).
4. The lanes compete. At the end the best parts of all three are merged into one engine and tested. So keep each idea in its own commit
   or patch with its measured gain, and note in PLAN250.md which files carry it.
Known (MEASURED, one MI50, claude lane build2): a launch takes about 4 us even with little work; output head 730 GB/s; short products
240-350 GB/s; one card with the whole model 87 tok/s raw. One card alone cannot reach 250: 3.25 GB per token.

UPDATE 12 (2026-12-22 12:15, order of the owner: fuse Neon's plan with the claude lane's):
Branch qwen4/fused, folder fused/src, starts from neon dd132e1. Only the claude lane writes there. Neon goes on in neon/src with Opt 4 and 5
(the merged launch) and commits each step alone, so that it can be taken over. Astra keeps racing on its own route.
From the claude lane, MEASURED on card 1 (claude/work/bench/kernels1_card1_1201.log), sources in claude/src/ops/kernels/q4/q4_fast.hip:
q4_gemv1_c2r1 (12288 x 2048 in 27.8 us; direct loads, no LDS, one row per wave), q4_hc_down1 5.0 us, q4_hc_up_m1_b2 10.9 us,
q4_gemv_out_t_m1_p2t2 19.8 us, q4_gdn_t1_b2 18.9 us. MTP: tokens per step 1.86 / 2.57 / 3.20 with 1 / 2 / 3 drafts (one chat of 96 tokens).
Warning for the resident 60-group launch: it waits inside the card, so all groups must fit at once; if another launch still holds
slots, it hangs. Give every such wait a time limit and an error word, as ar_cells does.

UPDATE 13 (2026-12-22, review of neon/src/ops/kernels/q4/vj_q4_tp3_fused.hip before its first card run; neon please fix):
l2_grid_sync: after a timeout only thread 0 returns false, the other 255 go on with unfinished data, and every later wait spins the full
2 s again (80 launches per step). Share the result with the whole group through LDS, always set a status word (also without exchange),
and leave after 50 us once the status is set, as bar0_poll_pair does. The host must stop the run on that status.
Do not start this kernel with other work beside it (no launch without barrier before it).
MTP: qwen4/fused removes the copies of the hidden state between drafts and lets the card write tokens to host memory.

UPDATE 14 (2026-12-22, new goals from the owner, for all lanes): one chat on three cards at least 280 tok/s raw and 500 tok/s with MTP
(replaces 250), and also optimise prefill and prefill CACHING (a prompt whose beginning was already seen must not be computed again).
Budget: 3.57 ms per raw step; 6.4 ms per MTP step at 3.2 tokens per step. The claude lane builds the prefix cache and the prefill without
host round trips in fused/src; neon continues with the merged launches (steps 2-5) and the grouped experts for prefill; astra as before.
Chunks stay at 32 rows or fewer.

UPDATE 15 (2026-12-22 12:28, order of the owner): Neon is out of quota until about 14:00. A second Astra (through pi) takes over its remaining
steps as lane "pi" (pi/src, branch qwen4/pi, cut from qwen4/fused, which now holds Neon's steps 1-4). The first astra lane goes on as before.

UPDATE 16 (2026-12-22, gate review of the fused plan): see the correction at the end of FUSED_PLAN.md: about 234 raw and 379 MTP, not 273 and 510.
Lane pi: check the occupancy of the merged launch first (60 groups x 4 waves = one wave per SIMD; can it hold 2-4 groups per unit with <= 40 VGPR?),
then your task 1, then task 4 (merged sites for 2-4 rows) BEFORE tasks 2 and 3. The claude lane takes the host time between steps.
PCIe: one card runs at 8 GT/s x8, the others x16. Do not assume 24 GB/s.

UPDATE 17 (2026-12-22 12:45): qwen4/fused now contains a289ab6 of lane pi (reviewed, thanks: the BAR timeout exit was a real hang). freeze.py now also
pauses compilers and tests below /pi; the agent itself is left alone. The claude lane is changing step_batch and mtp_step_batch in q4_runtime.hpp
(record_step / record_draft: the next step is recorded while the cards run; inputs written directly instead of six blocking copies). Lane pi: commit
your current work, then merge qwen4/fused once this lands, and make new launches part of record_step / record_draft. Anything that changes a packet
must be in StepShape.

UPDATE 18 (2026-12-22 12:50): 2566e03 on qwen4/fused has record_step / record_draft. Lane pi can merge it now.

UPDATE 19 (2026-12-22, Nano's line): DeepSeek has the cards now, up to 40 min of timings. Then our block of about 40 min, then Nano's last 20-25 min.
Queue nothing until the claude lane removes GPU_PAUSE.

UPDATE 20 (2026-12-22 13:17) FIRST MEASURED three-card runs of qwen4/fused 2566e03 (fused/work/run_1310): check 64/64 PASS. One chat raw 91 tok/s
(10.97 ms per step, the forecast was 4.3), MTP 85-148, prefill 480-495. The cause is not known yet, profile is queued.
BUG, every lane that uses vj_q4_lin_gdn_verify: it stored the new drafts into pend_k / pend_v / pend_gb while other passes and groups were still replaying
the last round from there. MTP text was wrong and different on each run. Fixed in fused/src (two banks, pend_after()), test_emu_mtp_rounds covers it.
Also: the first use of a token reads 16 pages of the n-gram table from disk one by one (+3 to 5 ms per step), now requested together.
fused/work/check.sh now runs its three parts side by side and returns an exit code.

UPDATE 21 (2026-12-22 13:32) MEASURED profiles, one chat raw, three cards, GPU time per step (fused/work/prof_*.log):
  merged launch 60 groups 10.70 ms | 120 groups 9.72 | 240 groups 9.73 | separate launches 9.38 (--no-merge)
The merged launch brings NOTHING, at any group count. Stop work on it (also the merged verify step). Separate launches are the default from now on.
Largest costs, separate, us per step (launches): router 2663 (40, one thread searched the top 8 alone: fixed in fused, all threads now), exchange + combine
1363 (80 = 17.5 each), hc_up 971 (80 = 12.3 each for 2.1 MB), moe_down 1226 (40 = 31 each), hc_down 509 (80), qkv set 515 (40), conv+gdn 386 (30),
output 373 (40), moe_up 482 (40), head 252, full attention 239, n-gram mix 132 (one launch).
A 60-group launch reads its rows one after another: latency, not bandwidth. Rule: enough groups that all reads are in flight at once.
Lane pi, new order: (1) moe_down 31 us -> below 12, (2) hc_up 12.3 -> below 7, both with one row, bit-equal to the present kernels; (3) your prefill patch;
(4) ple_mix 132 us. The test timer now counts CPU time (fused/src vj_q4_tp3_fused.hip): the failures in verify17 / idx17 came most likely from the pause.

UPDATE 22 (13:43): run only ONE test_q4_tp3 at a time on this machine. Five at once (900 waiting threads) starve each other and take over 8 minutes instead of 1-3.
Take the flock at the start of main() from fused/src/tests/test_q4_tp3.cpp into your copy.

UPDATE 23 (2026-12-22 13:54) Merged in fused: lane pi's 50df4f7, 135ea96, bb04760 (hc_up streams, expert slots, prefill). MEASURED, card time, three cards:
  raw 7.00 -> 5.94 ms per token | checking 4 tokens 18.2 -> 14.2 ms | 32 prompt tokens 59.8 -> 52.1 ms.
fused also has: vj_q4_router_topk parallel, vj_q4_gemv_m4_q8_4w (260 groups, bits equal to one row), split recurrence (vj_q4_lin_gdn* with 8 x v_heads groups +
vj_q4_lin_norm; build15, on the cards now). Merge qwen4/fused before you go on.
MTP is computed correctly: --path-test shows that one input step of rounding moves scores as much as the change from one row to several.
Lane pi, next, in this order: (1) vj_q4_hc_up_mix_m4_q8 / _m8_q8: 30 us per launch with 4 rows, 67 with 32, against 7.6 for your one-row version: same idea, all streams at once,
same bits as one row; (2) vj_q4_ple_mix: 132 us with 1 row, 522 with 4, 3340 with 32, ONE group: split it (your ple21 draft fails the gate with 52/54 VGPR, limit 48);
(3) vj_q4_gemv_set_m16_q8 147 us and vj_q4_gemv_m16_q8 66 us per launch with 32 rows; (4) vj_q4_moe_plan 35 us with 32 rows, one group.
fused itself takes: exchange (15 us with 1 row, 74 with 32), one launch less per site, prefill scheduling.

UPDATE 24 (2026-12-22 14:02) Card block over: Nano, then DeepSeek. GPU_PAUSE is set. MEASURED, one chat, three cards, two prompts of 21 and 32 tokens, 3 runs each (build15 = 093b4b1):
raw 159 tok/s | MTP 1 draft 163-169 | 2 drafts 190-206 | 3 drafts 201-207 | prefill in chunks of 32: 692 tok/s (32 tokens). At 13:35 it was 134 / 115-118 / 135-144 / 140-148 / 519.
Several chats with the older build9: one engine per card, 24 chats 831 tok/s in total; one engine over three cards 557.
During DeepSeek's block: no builds and no tests by any lane (freeze.py pauses them).

UPDATE 25 (2026-12-22 14:14) DeepSeek measures final22-split_long now; then Nano about 18 minutes, then two more DeepSeek loads. No builds or tests during its loads. The running pi test hc23/test_q4_tp3 was paused by hand (SIGSTOP) and continues afterwards.
QUALITY: llama.cpp on the CPU with the same weights agrees with 191 of 194 tokens of build15 (raw), and with 569 of 582 of build9. Open: 28-token prompt, third token: build9 raw chose 561, llama.cpp prefers 1156 by 2.7 to 4.6. Do not call that rounding until it is explained.
In fused/src, uncommitted: router and experts for several rows add up like the one-row kernels (router confirmed on the cards, experts not yet), -ffp-contract=off for all kernels, vj_q4_ar_hc_combine requests its reads before the exchange.
fused/build16/test_q4_tp3 failed (exit 1) because the test still used the old MoeReduceKA layout; fixed in the source, not rerun yet.

UPDATE 26 (2026-12-22 14:59) fused HEAD = router/experts with one-row rounding, -ffp-contract=off (tools/q4/build_q4.sh, keep it), vj_q4_ar_hc_combine reads ahead (42 registers, 5 waves). pi's hc_up, m16 and ple split are being merged on top (build20, not yet on the cards).
Next for lane pi, after merging qwen4/fused: 1. vj_q4_moe_plan (35 us per layer in prefill, one group: build the task list in parallel), 2. vj_q4_gemv_m4_q8_4w in prefill (4.2 ms per 32 tokens), 3. vj_q4_full_attn for 4 rows (100 us per launch, 1.0 ms of a check step), 4. vj_q4_lm_head_m4_q6k (462 us, one row needs 256).
Same bits as the one-row kernel is a requirement for every several-row kernel; prove it with memcmp in tests/test_q4_emu.cpp.

UPDATE 27 (2026-12-22 15:37) MEASURED build20 = fused 8237e08, one chat, three cards, 7 prompts of 21-34 tokens, 3 runs each:
raw 155-163 tok/s (6.1 ms) | MTP 1 draft 174-204 | 2 drafts 176-241 | 3 drafts 171-239 | prefill 850 tok/s (one 32-token chunk).
EXACT: MTP text = raw text in all runs; the path test shows 0.00000 score change for every several-row path and for rollback (prompts 26 and 28); verify-batch 64/64. KEEP IT THAT WAY.
28-token prompt: the third token is now 1156, the choice of llama.cpp.
Reading ahead in vj_q4_ar_hc_combine brought nothing in raw (15.6 us per launch, before 15.2).
Card time against the clock (profiled): 32 prompt tokens 35.7 of 47.5 ms, check of 4 tokens 10.7 of 13.5 ms. The rest is waiting outside the kernels: fused takes that next.

UPDATE 28 (2026-12-22 15:51) NEW ORDER for lane pi: RAW speed, one row, three cards. Now 6.1 ms per token; goal 3.6 ms. Kernels are the target, not the launch count (merged launches lost).
Raw cost per token (launches), build20: exchange+combine 1214 us (78, fused takes it), hc_up_streams 609 (79), hc down gemv_m1_q8_4w 510 (78), router_fused 447 (39), gemv_set_m1 407+121 (38), lin_conv_gdn_m1 385 (29),
attention out gemv_m1_q8 383 (39), slots_q6k 359 (23), moe_up q4k 280 (23), lm_head 251, full_attn 237 (9), slots_q5k 224 (15), moe_up q5k 211 (15).
Every one of them reads only a few hundred KB per launch, so time is latency, not bandwidth: all reads in flight at once, no second dependent read, no barrier that is not needed, no serial thread.
Order: 1. vj_q4_lin_conv_gdn_m1 (13 us) and vj_q4_full_attn for one row (26 us), 2. vj_q4_gemv_set_m1_q8 and vj_q4_gemv_m1_q8 (10-14 us), 3. vj_q4_router_fused_m1 (11 us), 4. slots_q6k/q5k (15 us).
Rules: a changed one-row order must be changed in the several-row kernel too (memcmp test), gate <= 48 registers, both emulator tests, one commit per kernel, no GPU jobs. Merge qwen4/fused first.
MEASURED since: MTP text = raw text everywhere; llama.cpp agrees with 657 of 679 tokens and differs from itself just as much when its portion size changes.

UPDATE 29 (2026-12-22 15:53) ORDER for lane neon (back after its quota pause): the MTP check step, 4 rows, three cards. Merge qwen4/fused into qwen4/neon first; fused already holds your merged launch (off by default, it measured slower), your plan and all pi kernels.
Card time of one check, build20: 10.7 ms. Largest that nobody else has: moe_up_grp q4k 739 us + q5k 520, gemv_set_m4_q8 746+211, gemv_m4_q8 570, moe_dn_grp q6k 378 + q5k 265, router_topk 295, moe_reduce 218, lin_gdn_verify 422.
Goal: half of that. Weights are read once for up to 4 rows, so aim at the time of the one-row kernel plus arithmetic: all reads in flight at once, enough groups, no serial thread.
pi has: planner, full_attn verify, Q6_K head, hc down (done) and the one-row kernels. fused has: exchange, host side.
Rules: bits equal to the one-row kernel (memcmp in tests/test_q4_emu.cpp), gate <= 48 registers, both emulator tests, one commit per kernel in your lane, no GPU jobs, nothing pushed, nothing outside neon/. Forecasts are never measurements. While builds are frozen (others measure), write code or wait.

UPDATE 30 (2026-12-22 16:25) fused 7c58098 + a commit for the n-gram rows; Neon 0c88528 will be merged next.
- Build24, short prompts: raw 160-168, MTP1 185-216, MTP2 186-253, MTP3 181-253 tok/s; all texts equal the raw text.
- Long context (1127 tokens): raw only 106 tok/s, 9.4 ms per token against 6.0. Cause: full_attn walks the context serially.
  fused TAKES THIS KERNEL ITSELF (vj_q4_attn_scores + vj_q4_attn_values, one pair for all row counts, 32 partial sums in fixed order).
  Lane pi: skip full_attn M1, work on the rest of UPDATE 28. Lane neon: do not touch vj_q4_full_attn.hip either.
- tests/test_q4_emu.cpp must include vj_q4_kquant.hip only once (both lanes had added it).

UPDATE 31 (2026-12-22 17:20) Results and next order for lane pi.
MEASURED: your six raw kernels are good: card time per raw token 5.55 -> 5.18 ms together with a denser exchange (fused, three fp16 values per cell; also check of 4: 9.35 -> 9.07 ms, 32 prompt tokens 32.3 -> 30.6 ms).
Best now: raw 184 tok/s short prompts (build31), long prompt 1127 tokens raw 174, MTP3 287.
fused keeps the exchange (vj_q4_ar_hc_combine): do not touch it. Next for pi, after merging qwen4/fused, one commit per kernel:
A. 32 prompt tokens, us per launch (launches): vj_q4_moe_up_grp_f32_q4k_q8 118 (24) and _q5k 125 (16), grid 6336 groups; vj_q4_attn_values 129 (10); vj_q4_gemv_set_m16_q8 88 (30);
   vj_q4_hc_up_mix_m8_q8 42 (80); vj_q4_router_logits_m4 51 (40, 8 tiles of 4 rows: try 8 or 16 rows per weight load); vj_q4_lin_gdn 57 (30); vj_q4_moe_dn_grp_f32 68 (40); vj_q4_gemv_bf16_m4 645 (1, n-gram).
B. Check of 4 rows: vj_q4_moe_up_grp_f32 26-29 (40), vj_q4_gemv_set_m4_q8 25 (30), vj_q4_hc_up_mix_m4_q8 11.9 (81), vj_q4_attn_values 33 (10), vj_q4_lm_head_m4_q6k 318 (1).
C. Raw: vj_q4_lm_head_q6k 251 (1), vj_q4_gemv_bf16 58 (1).
Rules as before: every row count gives the same bits as one row, strict gate, no GPU jobs, test_q4_tp3 once per kernel.

UPDATE 32 (2026-12-22 17:22) MEASURED launch cost on one MI50 (fused/work/launch/*.cpp); replaces "a launch takes about 4 us":
- An empty launch with wait and agent flush takes 1.27 us, up to 64 groups. No flush, no wait or timing collection off: the same. System flush: 2.47 us. Arguments from the L2 instead of uncached VRAM: the same.
- Starting groups: about 2.3 ns per group of one wave, 2.9 ns per group of four. 260 groups 1.8 us, 582 groups 2.8 us, 1024 groups 4.1 us, 4096 groups 13 us (launch included).
- So 525 launches cost 0.7 ms of 5.2 ms per raw token. The rest is the kernels' own time: dependent memory trips, barriers, too few reads in flight. Above about 500 groups prefer 4 waves per group to more groups.

UPDATE 33 (2026-12-22 17:37) Many chats, build33, total tok/s: one engine per card 419 (4), 686 (8), 807 (16), 1072 (24); one engine over three cards 449, 541, 777, 872. Prefill cool: 1019 tok/s (512 tokens).
Long measurements show falling prefill because the heat guard pauses the cards above 82 C; that is not a kernel problem.
Rows 5..16 lack good kernels (us per launch, three cards; 4 rows -> 8 -> 16 -> 24): gemv_set 25 -> 41 -> 51 -> 85; hc_up_mix 11.9 -> 19.3 -> . -> 34; gemv 12.6 -> 21 -> 29 -> 43; router with choice 12.4 -> ~20 (two tiles, now in fused) -> 40 -> 48;
lm_head 318 -> 776 -> . -> 1487; moe_up_f32 26 -> 42 -> . -> 93.
ORDER for pi after UPDATE 31, group D: vj_q4_gemv_set_m8_q8 / _m16_q8 (one wave holds one weight row; read the next row ahead while computing), vj_q4_lm_head_m8_q6k (776 us for 8 rows, 318 for 4), vj_q4_router_logits_m4 for 9..32 rows.

UPDATE 34 (2026-12-22 18:25) Measured kernel by kernel (build36 -> build37, us per step, 24 chats): router_logits_m8 1564 -> 1301 GOOD; gemv_set_m16 3104 -> 3019 good; lin_conv_gdn_m1 1658 -> 1666 no change;
hc_up_mix_m8 with residuals loaded ahead 2668 -> 3191 WORSE (8 chats 1472 -> 1602): fused keeps the old form, do not bring it back. Merged up to 46868f5f.

UPDATE 35 (2026-12-22 18:50) build38 = fused with pi up to 46868f5f, all exact. Card time: raw 5.16 ms, check of 4 rows 8.81 (was 9.03), 32 prompt tokens 29.0 (was 29.7), draft 0.57.
Good: single-pass expert groups (check: moe_up -200 us), bf16 products (24 chats -146 us). Speeds: raw 192, MTP3 256 short; long prompt raw 187, MTP3 299; prefill 1080 (512 tokens), 1001 (2048); chats 460/588/819/911 one engine, 424/704/842/1101 one per card.
Prefix cache now also keeps finished replies (PrefixCache::remember). Next in fused: pi up to 45ceff76.

UPDATE 36 (2026-12-22 19:08) build40 = fused with pi up to 45ceff76, all exact. Check of 4 rows 8.44 ms (was 8.81; set4_k2048 959 -> 641 us, very good). MTP3 268 short, 308 long prompt; raw 194; chats 480/591/831/917 one engine, 429/726/842/1100 one per card.
The 16-wave raw head and the four gates together: no visible change. Largest costs of a check of 4 now: exchange 1115, hc_up_mix_m4 ~930, moe_up ~970, gemv_m4_4w 760, gemv_set 641, moe_dn_q6k 550, gemv_m4 527, lin_conv 432 us.
Next in fused: pi up to 28a78c32. The same shared tile for vj_q4_gemv_m4_q8 (K=1024) and vj_q4_gemv_m4_q8_4w is the next target for lane pi.

UPDATE 37 (2026-12-22 19:23) ORDER for lane pi (replaces every earlier list). 74abd9bf, a4eed971 and b0726d3a are taken over into fused and measured there next; do not repeat them. us per step, three cards, build40:
A. Check of 4 rows (8437 us in all, the MTP goal hangs on it): vj_q4_moe_up_grp_f32 q4k+q5k ~975; vj_q4_hc_up_mix_m4_q8 ~930; vj_q4_moe_dn_grp_f32 q6k 550 + q5k; vj_q4_lin_conv_gdn_m1 with 4 rows 432; vj_q4_router_fused_m4.
B. Raw (5160 us in all): vj_q4_hc_up_streams 605 (the largest kernel after the exchange), vj_q4_gemv_m1_q8_4w 539, vj_q4_gemv_set_m1_q8 387+117, vj_q4_router_fused_m1 385, vj_q4_moe_up_hiocc 283+218, vj_q4_slots 286+189, vj_q4_lin_conv_gdn_m1 275, vj_q4_gemv_m1_q8 269.
What worked: one shared activation tile for all output waves, loads requested before the barrier, one pass per wave. What did not: loading residuals ahead of the gates for 8 rows; more waves for the raw head.
Take A and B in turns, the largest first. One commit per kernel after its checks. If two forms of a kernel are plausible, keep both selectable by an environment variable and name it in NOTES.md: fused measures both.
Same summation order everywhere, <= 40 VGPR, no scratch. The exchange (vj_q4_ar_hc_combine) and tools/q4/q4_cache.hpp belong to fused.

UPDATE 38 (2026-12-22 19:30) build41 measured (pi up to 28a78c32), all exact: gemv_set_m8 pipeline 1474 -> 1248 us at 8 chats GOOD (one engine per card: 16 chats 888, 24 chats 1150 tok/s in all).
gemv_set_m16 pipeline WORSE with full 32-row chunks (2581 -> 2673, 766 -> 831): fused keeps gemv_tile16<true>; do not bring it back. Raw BF16 prefetch 167 -> 142 us good.

UPDATE 39 (2026-12-22 19:55) build42 measured (pi up to a4eed971), all exact: lm_head_m8 in 16 waves 1488 -> 1258 us at 24 chats GOOD; gemv_m4_q8 tile 508 -> 426 at 4 rows GOOD;
hc_down tile4: 2 rows 725 -> 558 GOOD, 3 rows same, 4 rows 756 -> 802 WORSE: fused uses it for M <= 2 only (keep that condition). Speeds: raw 196, MTP1 250, MTP3 268 short; chats 434/730/928/1178 one engine per card.
Next in fused: pi up to 7ecf4afe.

UPDATE 40 (2026-12-22 20:20) build43 measured (pi up to 7ecf4afe), all exact: raw inputs first in mix-up 592 -> 560 us (raw), 933 -> 893 (4 rows) GOOD; check_up_q4k/q5k no visible change.
Do not put two forms with different group sizes or LDS into one kernel: vj_q4_gemv_m4_q8_4w went 756 -> 896 us that way. fused has vj_q4_hc_down_tile4 (M <= 2) as its own kernel now.
Next in fused: pi up to 2c9d53d0.

UPDATE 41 (2026-12-22 20:45) build44 measured (pi up to 2c9d53d0), all exact: check_dn 795 -> 593 us, lin_conv_check 215 -> 124, hc_down_tile1 525 -> 389: all GOOD. Check of 4 rows 7.99 ms (was 8.42). MTP3 276 short, 320 long prompt.
set1_tile WORSE: 381+116 -> 470+150 us and the exchange waits 250 us longer (raw 5.07 -> 5.33 ms). Off by default now (VJ_Q4_SET1_TILE turns it on). Thank you for the VJ_Q4_OLD_* switches: keep doing that.
Next in fused: pi up to 810d9147 (router_pair, up_wide, router_check).

UPDATE 42 (2026-12-22 20:52) ORDER for lane pi (replaces every earlier list). a23823b7, f679bd15 and 63e8a1b4 are taken over and measured in fused; do not repeat them. us per step, three cards, build44:
check4: ar_hc_combine/16 1205, hc_raw_first_m4/64 924, gemv_m4_q8_4w/260 776, router_fused_m4/257 497, gemv_set_m4_q8/1158 488, check_up_q4k/1584 469, gemv_m4_q8/512 428, lin_gdn_verify/384 425, attn_values/192 362, check_dn_q6k/528 344, check_up_q5k/1584 324, lm_head_m4_q6k/64 305, check_dn_q5k/528 248, 
prefill: ar_hc_combine/128 4378, hc_up_mix_m8_q8/256 3380, gemv_set_m16_q8/580 2564, moe_up_grp_f32_q4k_q8/6336 2277, hc_down_tile8/260 2205, lin_gdn/384 1844, router_logits_m8/1028 1776, gemv_m16_q8/256 1753, moe_up_grp_f32_q5k_q8/6336 1609, moe_dn_grp_f32_q6k_q8/4224 1563, moe_dn_grp_f32_q5k_q8/4224 1078, attn_values/1536 1053, gemv_set_m16_q8/512 772, 
A. Prefill with 32 rows (29 ms in all): hc_up_mix_m8, gemv_set_m16, moe_up_grp_f32 (q4k and q5k with many tasks), hc_down_tile8, lin_gdn, router_logits_m8, gemv_m16. Every kernel you improve here also helps 16 to 24 chats.
B. Check of 4 rows (8 ms): hc_up_mix_m4 form, gemv_m4_q8_4w with 3 and 4 rows, lin_gdn_verify, moe_plan and moe_reduce (small kernels with fixed cost: can plan or reduce join a neighbour?).
C. Host side of the check: "inputs 0.28 ms" per check of 4 rows (n-gram rows from the drive, upload). Find what takes the time in tools/q4/q4_runtime.hpp (step_batch) and reduce it.
Keep every old form selectable with VJ_Q4_OLD_*. Tests bit for bit against the old form, <= 40 VGPR, no scratch, never two forms with different group sizes in one kernel. The exchange and q4_cache.hpp belong to fused.

UPDATE 43 (2026-12-22 21:15) build45 measured (pi up to 810d9147), all exact. up_wide 509 -> 397 us GOOD. router_pair, router_check: no gain in a direct comparison, off (VJ_Q4_ROUTER_PAIR, VJ_Q4_ROUTER_CHECK turn them on).
Raw 206 short, 198 long prompt (4.84 ms card time); MTP3 279 / 320. Next in fused: pi up to 07826086, each new form compared with its old one.

UPDATE 44 (2026-12-22 21:50) build46 measured (pi up to 07826086), all exact. hc_raw_first_m8 3349 -> 3142 us and set16_pair 3344 -> 3193 per 32 prompt tokens GOOD; slots16 -24 us raw, kept.
out1_tile VERY BAD (raw 280 -> 1836 us, 6.31 against 4.78 ms per token), gdn_early no gain: both off (VJ_Q4_OUT1_TILE, VJ_Q4_GDN_EARLY). tile1_q8 is now slow in two kernels: do not use that form again for one row.
Next in fused: pi up to 55659e59, each new form compared with its old one.

UPDATE 45 (2026-12-22 22:16) ORDER for lane pi (replaces every earlier list). 8dc0429a to 1d1ee6f3 are taken over and measured in fused next; do not repeat them.
Raw, us per token, three cards (build46; ignore out1_tile, it is off): out1_tile/512 1835, ar_hc_combine/4 777, hc_raw_first/64 586, hc_down_tile1/130 404, router_fused_m1/257 397, gemv_set_m1_q8/1158 395, gdn_early/12 289, slots16_q6k/128 280, lm_head_q6k/64 243, up_wide_q4k/216 226, slots16_q5k/128 186, up_wide_q5k/216 169, attn_values/192 137, gemv_set_m1_q8/1024 120, attn_scores/192 68, gemv_bf16/128 58, gemv_bf16/1024 47, gemv_bf16/32 42, full_prep_fused/13 42, norm_q8/4 24, 
Check of 4: ar_hc_combine/16 1252, hc_raw_first_m4/64 940, gemv_m4_q8_4w/260 768, router_fused_m4/257 511, gemv_set_m4_q8/1158 480, check_up_q4k/1584 471, lin_gdn_verify/384 424, gemv_m4_q8/512 416, attn_values/192 365, check_dn_q6k/528 346, check_up_q5k/1584 324, lm_head_m4_q6k/64 304, check_dn_q5k/528 249, attn_scores/768 225, moe_plan/1 165, moe_reduce/128 163, 
A. Raw is at 4.8 ms card time and must reach 3.6. First write a table into NOTES.md for every raw kernel: bytes read per launch, launches, the time these bytes need at the card's memory bandwidth, the measured time, and what fills the difference (barriers, few waves in flight, latency of dependent loads, group start). An empty launch costs 1.27 us, about 2.3 ns per one-wave group.
B. Then take the kernels with the largest gap in us per token, largest first: probably hc_up (raw_first), router_fused_m1, gemv_set_m1, slots16, up_wide. tile1_q8 failed twice, find out from the machine code why before using a shared tile for one row again and write the reason down.
C. Kernels that run one after another with a barrier between them although neither needs the other's result: list them with both names, and let them overlap where the data allows it (one commit each, switchable).
Keep every old form selectable with VJ_Q4_OLD_*, bit for bit tests, <= 40 VGPR, no scratch. The exchange and q4_cache.hpp belong to fused.

UPDATE 46 (2026-12-22 22:20) build47 measured (pi up to 55659e59), all exact, us per 32 prompt tokens: router_logits_pair8 1774 -> 1198, out16_pair 1736 -> 1532, gdn_gates 1879 -> 1695, all GOOD; prefill_up same at 32 rows, -286 at 8 chats, kept.
hc_down_quad8 WORSE (2198 -> 2695): off (VJ_Q4_DOWN_QUAD8). Raw 207 short, 199 long; MTP3 277 / 320; prefill 1114 (512), 1030 (2048); 24 chats 1202 one engine per card, 949 one engine.

UPDATE 47 (2026-12-22 22:55) build48 measured (pi up to 1d1ee6f3), all exact. Direct comparison, MTP3 on two short prompts: new 297.6; with old gate 294.6, old down34 295.9, old plan 295.9, old inputs 296.1, old verify_gdn 298.3.
So hc_gate_first_m4, hc_down_quad4, router_plan and the prepared inputs stay; verify_gates is off (VJ_Q4_VERIFY_GATES). Check of 4 rows 7.92 ms. Raw 208 / 200, MTP3 283 / 325, prefill 1132 (512), 1044 (2048), 24 chats 1209 / 971.
Next in fused: pi up to b2712749.

UPDATE 48 (2026-12-22 23:35) build49 measured (pi up to b2712749), all exact. Direct comparison raw tok/s: new 210; old router_wave 209.1, old masked slots 209.4, old gdn gate 208.0, old gate1 210.2 (no difference). All kept. Raw 211 short, 202.5 long; MTP3 284 / 326.
In fused now: pi up to 3405ca6c and vj_q4_ar_hc_ahead (exchange reads residual and norm weights while it waits; VJ_Q4_OLD_EXCHANGE selects the old one).

UPDATE 49 (2026-12-23 00:05) build50 measured (pi up to 3405ca6c + vj_q4_ar_hc_ahead), all exact.
vj_q4_ar_hc_ahead GOOD: check of 4 rows 7.97 -> 7.83 ms, 8 chats 633 -> 651, raw +1 tok/s, MTP3 +6 (direct comparison). Stays on.
vj_q4_out1_full BAD: 280 -> 1843 us per token, raw 211 -> 159. Off. It is the third kernel with this fault: out1_tile (1836) and set1_tile were the same. The three have 20 to 24 VGPR, so 10 waves per SIMD run instead of 6 or 7, and all read weights with glc slc. HYPOTHESIS, being measured in build51: too many waves at once, not the shared tile. `Q4_SIX_WAVES` (q4_dev.hiph) reserves 40 VGPR; fused/work/waves.py FILE.co shows what a kernel really reserves (the gate table shows only what it uses).
vj_q4_hc_down_stripe, vj_q4_values_first, vj_q4_up_first_*: no gain or slightly slower, off (VJ_Q4_DOWN_STRIPE, VJ_Q4_VALUES1, VJ_Q4_UP_ORDER). d549e99a is taken over and measured next.

UPDATE 50 (2026-12-23 00:05) ORDER for lane pi (replaces every earlier list). First merge qwen4/fused into qwen4/pi.
Rule from now on: every new kernel that reads weights must reserve at least 28 VGPR (at most 9 waves), check with waves.py; if it needs fewer, add Q4_SIX_WAVES and say so in NOTES.md.
us per 32 prompt tokens (build50, rank 0): ar_hc_ahead 4210, hc_raw_first_m8 3138, set16_pair/580 2458, prefill_up_q4k 2340, hc_down_tile8 2194, gdn_gates 1700, prefill_up_q5k 1637, moe_dn q6k 1565, out16_pair 1551, router_logits_pair8 1187, moe_dn q5k 1092, attn_values 1053, set16_pair/512 737, lin_conv 733.
Check of 4: ar_hc_ahead 1131, hc_gate_first_m4 943, hc_down_quad4 730, router_plan 571, gemv_set_m4 479, check_up_q4k 466, gemv_m4 427, lin_gdn_verify 423, attn_values 365, check_dn_q6k 353, check_up_q5k 320, lm_head_m4 305.
A. Prefill of 32 rows, largest first: hc_raw_first_m8, the grouped expert kernels (up and down), gdn_gates, attn_values. Same table as in UPDATE 45 A first: bytes, launches, floor, measured, what fills the gap.
B. Check of 4 rows, for MTP: hc_gate_first_m4, router_plan, lin_gdn_verify, attn_values.
C. One commit per kernel, each with its switch. Leave out changes for which the table shows less than 1 % of the step to win.
Keep every old form selectable with VJ_Q4_OLD_*, bit for bit tests, <= 40 VGPR, no scratch, never more than 32 prompt rows. The exchange, q4_cache.hpp and the wave cap on attn_scores / attn_values belong to fused.

UPDATE 51 (2026-12-23 00:30) build51: hypothesis of UPDATE 49 confirmed. With six waves out1 runs at 210 tok/s raw instead of 159, out1_tile and set1_tile also like the old forms (211.9 / 211.8 against 211.4 / 211.3), but not faster: stay off. scores_six GOOD (raw +0.8, MTP3 +2.5): on, VJ_Q4_OLD_SCORES_TEN selects ten waves. values_six no difference: off.
In fused now: pi up to d549e99a, set1_eight with six waves.

UPDATE 52 (2026-12-23 01:05) build52 measured (pi up to d549e99a), all exact. MTP3 286 short / 331 long, check of 4 rows 7.72 ms, prefill 1135 / 1050, 8 chats 652.
set1_eight BAD: raw 211 -> 201, and Q4_SIX_WAVES has no effect with 512 threads (waves.py: still 24 VGPR). Off (VJ_Q4_SET_GROUPS). head_retain, draft norms, draft fc, pool order: within the noise, kept.
scores_six: only up to 4 rows (32 rows: 549 instead of 477 us).
Fixed in fused: vj_q4_qsa_score wrote its blocks in random order and ignored everything beyond 12288 tokens; now ascending, limit 32768, engine refuses more.
In fused now: pi up to 5a9e73cf.

UPDATE 53 (2026-12-23 01:35) build53 measured (pi up to 5a9e73cf), all exact, us per 32 prompt tokens: gdn_lanes 1660 -> 762 VERY GOOD; values_pairs 1053 -> 951 GOOD; quartet8 no difference.
up16 BAD (up q4k 2341 -> 2586, q5k 1632 -> 1818): off (VJ_Q4_UP16). Single-pass down BAD at 32 rows (q6k 1558 -> 2303, q5k 1095 -> 1563), GOOD at 8 rows (1160 -> 1056): used up to 8 rows.
Raw 210 / 202, MTP3 286 / 334. Sparse attention checked on the cards: 2700 and 13000 tokens, all runs with and without drafts give the same tokens.
In fused now: pi up to f75331b3.

UPDATE 54 (2026-12-23 01:35) ORDER for lane pi (replaces every earlier list). First merge qwen4/fused into qwen4/pi.
Contexts above 2048 tokens are the new weak spot. One raw step: 4.7 ms at 1100 tokens, 6.6 ms at 2700, 8.9 ms at 13000. A step with 3 drafts: 13.5 ms at 2700 tokens (check alone 7.7 ms below 2048). The difference is sparse attention: vj_q4_qsa_score has ONE group of 4 waves per row for all blocks (512 floats of pool per block, 24 rounds of threshold search with 3 barriers each), 10 times per step, everything waits for it.
A. Split it: score the blocks in many groups (grid over blocks and rows), then select. For the selection fewer barriers: histogram or radix over the score bits, or the k-th best by counting per wave. Result bit for bit the same: the best idx_budget/4 blocks, ties to the smaller block, written ascending, up to kQsaMaxBlocks. test_emu_qsa_order must keep passing; add a case with M = 4 and rows of different length, including rows below the budget.
B. attn_scores / attn_values for sparse rows: blocks are ascending now, 4 tokens each are neighbours in the cache. Use that, as values_pairs does.
C. Dense scores wait for the pool only when sparse: check whether scoring all blocks but the newest can start before the pool is written.
D. Only then prefill at 32 rows with sparse attention (32 rows at once, same kernels).
Switches VJ_Q4_OLD_*, bit for bit tests, 28 to 40 VGPR reserved, no scratch, one commit per kernel. The exchange and q4_cache.hpp belong to fused. Do not touch the expert kernels for now.

UPDATE 55 (2026-12-23 02:10) build54 measured (pi up to f75331b3), all exact. verify_lanes 428 -> 312 us GOOD, values_check 365 -> 282 GOOD, packed plan 543 -> 532 kept, hc_pair4 BAD (941 -> 974): off (VJ_Q4_HC_PAIR4).
Check of 4 rows 7.55 ms, MTP3 291 short / 342 long, raw 211 / 203, prefill 1169 (512) / 1081 (2048), 24 chats 1206 / 971.
In fused now: pi up to d33b6ec5 (split block selection).

UPDATE 56 (2026-12-23 02:15) ORDER for lane pi (replaces every earlier list). c044ffee is taken over and measured in fused next. First merge qwen4/fused into qwen4/pi.
Goal 500 tok/s with MTP. One round with 3 drafts: check of 4 rows 7.55 ms + 3 drafts of 0.56 ms + host = about 9.4 ms for at most 4 tokens = 425 tok/s even if everything is accepted. So the check must take up to 8 rows (7 drafts). fused writes the other half at the same time: drafts looked up in the text so far (no card time), in tools/q4/q4_lookup.hpp and vj_q4_engine.cpp. Do not touch these two.
A. Verify and roll back up to 8 rows of one chat: conv_snap, ple_conv_snap, pend_k / pend_v / pend_gb, vj_q4_rollback_conv, replay in lin_conv_gdn_m1 and lin_gdn_verify, q4_draft_inputs.hpp. Own constant in q4_abi.hpp (kQ4MaxCheck = 8); vegajet::m5n::kMtpDepth belongs to Nano, leave it alone. Emulator test: check of 8 with every keep from 1 to 8 gives the same state bit for bit as that many single steps. One commit, no change for 4 rows or fewer.
B. Then the kernels of a check of 5 to 8 rows of ONE chat: which take the prefill path today and which the 4-row path twice? Table as in UPDATE 45 A. Goal: check of 8 rows in at most 11 ms (8 chats with one token each take 12.2 ms per step today). Largest first, one commit each, VJ_Q4_OLD_* for every change.
C. --step-profile (vj_q4_engine.cpp: only the function profile_steps) also prints a check of 8 with keep 8 and keep 3.
Rows must give the same bits as single steps. 28 to 40 VGPR reserved, no scratch.

UPDATE 57 (2026-12-23 02:35) build55 measured (pi up to d33b6ec5), all exact. Split block selection VERY GOOD: raw step at 2700 tokens 6.52 -> 5.39 ms, 3 drafts 12.5 -> 11.1; at 13000 tokens 8.93 -> 5.48 ms (112 -> 183 tok/s). sparse_scores and sparse_values: no difference, kept. Below 2048 tokens unchanged (raw 211 / 201, MTP3 290 / 342, prefill 1169 / 1083).

UPDATE 58 (2026-12-23 02:45) drafts copied from the text (tools/q4/q4_lookup.hpp, --lookup N with --baseline), check of 4 rows, 400 tokens, exact: rewriting a code file 397 -> 447 tok/s, quote and summary 358 -> 375. 260 of 264 copied drafts accepted in the code file, so longer checks pay off there.
In fused now: pi up to 344439cf (checks of 8), --lookup up to 7.

UPDATE 59 (2026-12-23 03:15) build56 measured (pi up to 344439cf), all exact. Checks of up to 8 rows with up to 7 copied drafts, 400 tokens: code file 399 -> 532 tok/s (GOAL 500 reached for this kind of text), quote and summary 361 -> 395. A round with 7 copied drafts takes about 13 ms.
Rest unchanged: raw 212 / 202, MTP3 292 / 339, prefill 1167 / 1080, 24 chats 1210 / 970. qsa_prefill: no difference, kept.
In fused now: pi up to b12c4e53. Next for fused: how many drafts to make per round, from the draft layer's own confidence (tools/q4/q4_lookup.hpp).

UPDATE 60 (2026-12-23 03:16) NEW ORDER for lane pi (replaces UPDATE 56; c044ffee to b12c4e53 are in fused and being measured as build57, 0614830a comes next). First merge qwen4/fused.
Facts: one draft costs 0.56 ms on the cards, 236 us of that is vj_q4_head_retain over all 248320 rows. MEASURED on 3000 generated tokens of 26 outputs: ids below 65536 or from 248000 on = 98.2 %, below 98304 or from 248000 on = 99.6 %.
A. Draft head over part of the vocabulary: only for drafts of the MTP layer (never raw, check or prefill), the first N rows plus the rows from 248000 on. N from VJ_Q4_DRAFT_VOCAB (default 98304, 248320 = everything, 0 not allowed), rounded up to what the shards and work groups need. Ids, best and second-best score must equal the full head restricted to those rows, bit for bit; partial results of groups that do not run must not be read (fill them or skip them in argmax). Fewer groups, same kernel if possible. A draft missing from the part is only a rejected draft, so the output stays exact. FORECAST, not measured: 236 -> about 110 us.
B. The other launches of a draft: norm_q8/1 60 us for 2 launches, hc_up_mix_q5k 34 for 3, moe_down 29: whatever has a clear gap.
C. Checks of 5 to 8 rows: take the profile the coordinator gets from build58 (fused/work/quick_pi58/steps.log, about 04:15) and work on the largest gaps there. Until it exists use your own list.
D. Raw, only on paper into NOTES.md: raw is 4.7 ms, the goal 3.6. For each launch of one layer: measured time, floor, what dominates. Then the three changes with the largest expected gain, including ones that change the layout of the weights or the split over the cards (a card with x8 PCIe is part of every exchange). No code for D before the coordinator has answered.
Rules as before: VJ_Q4_OLD_* switches, bit for bit tests, 28 to 40 VGPR reserved, no scratch, one commit per kernel after its full check. fused/work/check.sh now copies the source to OUT/src first, so you may edit while it runs.
fused keeps: the exchange, q4_cache.hpp, q4_lookup.hpp, vj_q4_engine.cpp (except profile_steps), and now a chat server in tools/q4/.

UPDATE 61 (2026-12-23 03:42) build57 measured (pi up to b12c4e53), all exact. Code file with 7 copied drafts, 200 tokens: all new 540 tok/s; old plan8 536, old conv8 540, old hc_full8 536, old down_ahead8 543. So vj_q4_hc_down_ahead8 is slightly slower: off by default in fused (VJ_Q4_DOWN_AHEAD8 turns it on). Check of 8 is still about 12.2 ms per round.
fused has a chat server now (tools/q4/vj_q4_serve.cpp, q4_chat.hpp, q4_backend.hpp), card test pending.

UPDATE 62 (2026-12-23 04:10) Chat server measured on the cards (fused/src/tools/q4/vj_q4_serve.cpp, build with build_serve.sh, test work/serve_test.sh): five replies equal with and without drafts and cache; short replies 273 to 298 tok/s, code 433 to 444; follow-up with 1720 tokens of history: first text after 73 ms (without the cache the prefill alone takes 1.7 s).
Adaptive number of drafts (DraftOdds in q4_lookup.hpp), 260 tokens, best of three, against 3 fixed: six short texts +0.5 to +7 %, 1127-token prompt -0.8 %. work/odds.py replays logged drafts (VJ_Q4_DRAFT_ALL=1); its forecast was +7 %, measured about +3 %.
build58 (pi up to bb33a572: compact draft head, draft norm, mix and slots, set8_pair) is being measured, each with its old form.

UPDATE 63 (2026-12-23 04:42) build58 measured (pi up to bb33a572), all exact. Compact draft head VERY GOOD: one draft 0.553 -> 0.346 ms; MTP3 293 -> 314 short, 339 -> 368 long, adaptive up to 7 drafts 326 short; 8 chats over three cards 668 -> 697 (set8_pair), 24 chats on one card each 1210 -> 1245. On the same prompts: full vocabulary 316, 65536 words 327 (98304 stays), old norm 323, old mix 325, old slots 325. Check of 8: 10.95 ms on the cards (quick_pi58/steps.log has the profile you asked for).
ANSWER to your raw paper (UPDATE 60 D), good work: all three proposals approved, for lane pi, in this order: 2 (HC up by output stripe and stream), 3 (quantize each slot once at the end of up), 1 (tagged stores in the producers; the exchange belongs to pi for this one, keep the old form selectable and leave status, deadlines, fp16 rounding and rank order as they are). One commit per proposal after its full check; tell me after each so I can measure it before you build on it. Reject a proposal yourself when the probe shows more than 40 VGPR or an extra launch without a gain on paper.
C (checks of 5 to 8 rows) comes after 2 and 3.
fused now takes: several chats at once with drafts (server and scheduler), q4_lookup.hpp, q4_backend.hpp, vj_q4_serve.cpp.

UPDATE 64 (2026-12-23 05:25) build59 measured (pi up to 181ae949), all exact, merged. Check of 8 rows 10.95 -> 10.47 ms on the cards; code file with 7 copied drafts, 200 tokens: 600 tok/s; old out8_pair 598, old hc_lanes8 590, old head_signed8 594. 8 chats over three cards 697 -> 726, 24 chats on one card each 1245 -> 1267. Raw, MTP3 and prefill unchanged.
fused has several chats at once with drafts now (tools/q4/q4_batch.hpp, test --many FILE with --chats N, work/many.sh), exact in all runs. Short prompts over three cards, plain -> drafts: 2 chats 315 -> 401, 3 chats 415 -> 487, 4 chats 502 -> 539, 8 chats 684 -> 710, 16 chats 895 -> 885. A round is almost only the check: 18.1 of 21.0 ms at 8 chats (15.8 rows). So for multi-stream, checks of 9 to 32 rows are what counts.
build60 (pi up to 621cf082: down_full8, router_rows8, hc_stripe1, pack slots) is being measured, each with its old form.
ORDER for lane pi after proposal 1 of UPDATE 63: checks of 9 to 16 rows, then 17 to 32. Same rules.

UPDATE 65 (2026-12-23 06:05) build60 measured (pi up to 621cf082), all exact, but none of the four is faster. All are off by default in fused now; these switches turn them ON: VJ_Q4_HC_STRIPE1, VJ_Q4_PACK_SLOTS, VJ_Q4_DOWN_FULL8, VJ_Q4_ROUTER_ROWS8 (the OLD_ names are gone, merge fused before you go on).
hc_stripe1: raw 213 -> 199 tok/s. 11.2 us per launch, hc_up_streams 7.1 (81 launches). Striping closed unless you can say from the counters or the code why it took 4 us longer.
Packed slots: raw 201 -> 199. Down gets faster (slots_q6k 276 -> 198 us, q5k 178 -> 128, together -127), up gets slower (wide_q4k 226 -> 301, q5k 170 -> 242, together +146). 54 groups of 1024 run two passes one after the other, each waits for its own weights. Proposal: request the weights of both passes before the first wait (watch 40 VGPR), or 108 groups of 512. If up stays at its old time, raw gains about 0.12 ms: worth it, please do this next.
down_full8 590 against 596 without, router_rows8 590 against 593: no gain.
build61 (6332c8db tagged stores in the producers, e3fda9d9 lanes above eight rows, 4e8c98aa verify_quad) is being measured, each with its old form.
fused: the chat server answers several chats at once with drafts, and has tool calls. Both tested on the cards, same texts as one chat alone.
ORDER for lane pi: packed slots as above, then checks of 9 to 32 rows (UPDATE 64).

UPDATE 66 (2026-12-23 07:15) build61 measured (pi up to 4e8c98aa), all exact, merged.
hc_lanes_batch GOOD: prefill 512/2048 1167/1082 -> 1211/1118 tok/s, 24 chats 970 -> 998, 16 chats 889 -> 916 plain and 865 -> 898 with drafts.
verify_quad: no difference, kept. Tagged stores in the producers: 4.73 ms per token against 4.69. The combine saves 95 us, but gemv out loses 79 and slots down 60. Off in fused, VJ_Q4_PRODUCER turns them on (VJ_Q4_OLD_PRODUCER is gone).
Proposal 1 to 3 of your raw paper are measured now, raw stays at 212 tok/s. Open for raw: the faster up for packed slots (5c8b36f7, measured in build62 with VJ_Q4_PACK_AHEAD).
fused: one chat through the multi-chat path (q4_batch.hpp) is as fast as the single-chat path now: 303 tok/s on seven short texts, 260 tokens, code file 594.
build62 (pi up to cd45ad3f: conv_many, router fold, set_tail, out_tail, pack_ahead) is being measured, each with its old form.

UPDATE 67 (2026-12-23 07:00) NEW ORDER for lane pi (replaces every earlier list). fcf05693 is seen, thank you; it comes in after build62.
Facts, one chat on ordinary text (the case that is furthest from its goal, 303 of 500 tok/s): a round brings 2.55 tokens in 8.5 ms, and 7.25 ms of that is the check, on average 3.6 rows. A raw token takes 4.7 ms. So checks of 2, 3, 4 and 5 rows decide.
Profile of 4 rows (fused/work/quick_pi61/steps.log, us per step; one row in brackets, partly other kernels): ar_hc_ahead 1117 (746), hc_gate_first_m4 943 (577), hc_down_quad4 732 (414), router_packed 527 (372), set_m4 483 (395), check_up_q4k 466 and q5k 317 (224, 169), gemv_m4_q8 427 (278), check_dn_q6k 347 and q5k 250 (276, 178), verify_lanes 321, head_m4 306 (239), values_check 281 (132).
A. The two HC kernels and the exchange with the combine: 2.8 of 7.5 ms. For each: floor by weights and data moved, what dominates, then the largest gap first.
B. 2 and 3 rows: they run the kernels for 4 rows. Where does a form that skips the empty rows, or reads them only once, save time? Measured checks (cards): 1 row 4.7 ms, 2 rows about 6.2, 4 rows 7.5.
C. 5 rows: the step from 4 to 5 costs about 1.4 ms because the kernels for 8 rows start there. Is 4 + 1 or a form with 5 or 6 rows better anywhere?
D. Then router_packed and moe up/down for 4 rows.
In build60 and 61, seven of the kernels were no faster or slower on the cards than the forms they replaced. Before a kernel gets its full check, write into NOTES.md in two lines why it should be faster (fewer passes one after the other, fewer bytes, fewer groups than compute units), and drop it if that does not hold.
Rules as before: the same bits, VJ_Q4_OLD_* for the old form, 28 to 40 VGPR reserved, no scratch, one commit per kernel after its full check. fused keeps q4_batch.hpp, q4_chat.hpp, q4_tools.hpp, q4_lookup.hpp, q4_cache.hpp, vj_q4_serve.cpp.

UPDATE 68 (2026-12-23 07:40) build62 measured (pi up to cd45ad3f), all exact, merged. set_tail and out_tail GOOD: 24 chats over three cards 998 -> 1028 tok/s (old set 1005, old out 1020). Router fold, conv_many: no difference, kept. Pack ahead: 4.65 ms per raw token against 4.68, still off (VJ_Q4_PACK_AHEAD).
build63 (63f19598 hc_check, e11fc81a ar_row, 9b155ac5 triples) is being measured on seven texts, each with its old form.

UPDATE 69 (2026-12-23 08:12) build63 measured (pi up to 9b155ac5), all exact, merged. One chat, seven short texts, 260 tokens, up to 7 drafts, second pass each: everything new 299 tok/s, old hc_check 292, old triples 294, old ar_row 308.
hc_check GOOD: 942 -> 776 us for 4 rows. Triples: small gain. ar_row BAD: 1118 -> 1503 us for 4 rows, off in fused (VJ_Q4_AR_ROW turns it on, VJ_Q4_OLD_AR_ROW is gone). So polling once instead of four times did not pay: M groups of 1024 on M compute units do the norm and quantize work of 4 streams in few waves.
build64 (f24cb496 head, 082da678 router_dual, 094864ea up8, 0972654e dn_plan) runs now.
ORDER for lane pi, one task: exchange + combine for 2 to 6 rows. Merge qwen4/fused first. ar_hc_ahead is the largest item of a check again: 1118 us for 80 launches, 14 us each; 1 row takes 8.1 to 9.3. From your own floor table: 7.2 us per launch on the slowest link at 4 rows, the link with x8.
1. Say from the code and existing timings what one launch waits for: link, polling, or the work after the last cell arrives. Which counters or timestamps would settle it? Write the measurement as a switch in the engine if it needs one, the coordinator runs it.
2. Then either fewer bytes over the x8 link (what has to go over it at all: could that card receive or send less, for example sums over two hops through a card with x16?), or combine work that starts per row as soon as the row is complete, in more groups than now.
No kernel without a forecast in us per launch from 1.

UPDATE 70 (2026-12-23 09:30) build64 and build65 measured (pi up to 8573d8e5), all exact, merged. One chat, seven short texts: 310 tok/s with the defaults of fused now.
Short head, dn_plan: no difference for one chat, kept. Off now, no gain: ar_compact (308 and 307 against 310 with the old form), up_check8 (up q4k 460 -> 489 us, q5k 316 -> 343), router_dual (526 -> 537 us). They are turned ON by VJ_Q4_AR_COMPACT, VJ_Q4_UP_CHECK8, VJ_Q4_ROUTER_DUAL, the OLD_ names are gone.
YOUR TRACE, check of 4, mean us of 79 sites, two runs (work/look/trace65.log), very useful:
  rank 0: entry to first poll 1.24, first poll to last ready 7.04 / 6.84, last ready to end 5.00 / 4.93, spread 4.46 / 4.65
  rank 1: 1.25, 10.36 / 10.51, 4.83 / 4.81, 3.52 / 3.52
  rank 2: 1.25, 10.10 / 10.50, 4.70 / 4.70, 2.82 / 2.60
Reading: ranks 1 and 2 get there about 3.4 us before rank 0, because of 6/5/5 heads and 192/160/160 values. That cannot be split more evenly with the same bits. Rank 0 still waits 7 us: send, link, polling. The 4.7 to 5.0 us after the last cell are ours: 80 x 4.8 = 0.38 ms of 6.9 ms per check of 4.
ORDER for lane pi: merge fused, then bring the time after the last cell from 4.8 us to 3 us or less for 2 to 6 rows. Which steps wait one after the other there (group vote, sum, inject, squares, LDS reduction, eight quantizers, stores)? Do work of a stripe as soon as that stripe is complete, instead of after the vote of all. The timeout check may come after the sum if a failed step is thrown away anyway: say whether that is safe. Forecast in us first, one kernel, then stop and report.

UPDATE 71 (2026-12-23) CLOSED by the owner: "[quote removed]". No more speed work, no new orders for any lane.
Live: `vegajet-qwen4`, installed in /srv/dev/opt/vegajet-qwen4/current, guide there in README.md (source docs/models/QWEN4.md on qwen4/fused). Kernels are those of build65, defaults of build65m.
Not merged: pi e7f20911 (ar_stripe), checked on the CPU only, never measured on cards.
