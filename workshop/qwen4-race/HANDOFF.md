# Qwen4-35B-A3B on three MI50: handoff, 27 Dec 2026

State: the swarm engine is LIVE in `vegajet-qwen4` since 27 December (owner order). Speed work stays finished: do not resume it unasked.

## Rules from the owner
- Only the abliterated weights: `/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit` (78 refusal tensors of gbuzhf's file in the unsloth file, newer 7 December draft layer kept; the word table is a link to `/srv/dev/ai-models/qwen/`). The original weights were deleted on 26 December with the owner's yes.
- Three cards as one engine (TP=3). Heat guard 82 C core / 69 C memory stays. Clocks and wattage only on request (1,725 / 1,140 MHz, 200 W).
- Closed: coarse block-32, StrideKV, IndexCache, MFlashKV, HorizonKV paging. On hold: DFlash2 drafts.
- Single changes under 0.35 ms a step at 30 chats are parked until 70 tok/s. Exact changes only, behind a switch.
- Ask before touching the live install (the owner approved the promotion of 27 December only).

## Live on the shared code (updated 29 December 2026 — Dual-Mode 250K + M=128 prefill)
- **Live now:** `/srv/dev/opt/vegajet-qwen4/current` -> `08d34198-swarm-ablit` (source committed in `/srv/dev-bulk/builds/qwen4-abc/track-a-250k` & `/srv/dev/projects/vegajet-public-release` commit `a30ea8ea` on `release/engines`). Rollback: `ln -sfn 9be0443d-swarm-ablit /srv/dev/opt/vegajet-qwen4/current` or `4fb9f5e5-swarm-ablit`.
- **Dual-Mode:** Default `vegajet-qwen4` uses Uncensored (`Qwen4-35B-A3B-UD-Q4_K_XL-ablit`, park `/srv/ai/work/qwen4-park`); `vegajet-qwen4 --stock` uses Stock (`Qwen4-35B-A3B-UD-Q4_K_XL` rev `3260a77d6f04`, park `/srv/ai/work/qwen4-park-stock`), sharing `Q8_0` Engram with mode+path-mixed `build_key` (zero cross-contamination). Both modes PASSED `live_test.py` (`1,678–1,679 tok/s` HTTP prefill, `298–416 tok/s` single, `508–510 tok/s` 4-chat).
- **250K & Prefill:** 16-bit QSA (`kQsaMaxBlocks=65536`, up to `--max-ctx 262144`, 16 resident 250K chats in 96 GB VRAM), `VJ_Q4_PREFILL_CHUNK=128` active in `serve.sh` (`98.3 s / 1,460 tok/s` @ 118K; `260.7 s / 1,423 tok/s` @ 250K), integrated Card 48 `VrMem1` soft-pause (`126/120/132`) in `core/heat_guard.hpp`.
- **Refuted / Parked (29 Dec):** Unsloth UD3.5 `UD-Q4_K_XL` (no raw tok/s gain), `VJ_Q4_MOE_SPLIT16` (`+0.23..+0.39 ms` slower), `VJ_Q4_QUEST_DPP` (`-0.22 ms` at `16:1` 250K, under 0.35 ms bar), stock DFlash2 Q8_0 (`128.3 tok/s` vs `314.6` native MTP-3+Suffix-7), 30× 85–100 tok/s push (hardware-floor NO-GO, realistic opt-in turbo ceiling ~59–64 tok/s/chat).

## Live on the shared code (installed 29 December, owner order)
Branch `qwen4/shared`, folder `shared/`: the live engine on `shared/engines-base` (run layer, heat pause, memory check). Same kernels, same words, same speed (20.61 against 20.58 ms with 30 chats), live test PASS. Live: `current` -> `4fb9f5e5-swarm-ablit`. Back: `ln -sfn 8b0dc9d6-swarm-ablit-thermal /srv/dev/opt/vegajet-qwen4/current`. Build: `shared/tools/q4/live/install.sh`.

## Live server
`vegajet-qwen4`: port 8090, up to 30 chats of 122,880 tokens, the certified exact swarm engine (kernels of `k10`, rebuilt from source and byte-identical), parked chats on the SSD. OpenAI and Anthropic APIs as before. Guide with options and measured numbers: `/srv/dev/opt/vegajet-qwen4/current/README.md`.

- Before 29 December: `/srv/dev/opt/vegajet-qwen4/current` -> `8b0dc9d6-swarm-ablit-thermal`. `~/.local/bin/vegajet-qwen4` is now a link to `current/vegajet-qwen4`.
- Back to the engine of 23 December: `ln -sfn ccb80696-ablit /srv/dev/opt/vegajet-qwen4/current` (tried with `--dry-run`; that folder was not changed, checksums equal before and after).
- Source: `live-swarm/`, branch `qwen4/live-swarm` (from `qwen4/swarm-attn`), not pushed or merged. Install a change with `tools/q4/live/install.sh`.
- Flags (environment): `--max-chats` (`VEGAJET_QWEN4_MAX_CHATS`, 30), `--max-ctx` (`VEGAJET_QWEN4_MAX_CTX`, 122880), `--park-dir` (`..._PARK_DIR`, `/srv/ai/work/qwen4-park`, "" off), `--park-gb` (`..._PARK_GB`, 24), `--park-idle-sec` (`..._PARK_IDLE_SEC`, 30), `--turbo` (`VJ_Q4_TURBO=1`, off).
- Drafts by running chats: up to 8 three drafts and up to 7 copied, 9 to 20 one draft and copies, 21 and more none.
- Parked: only the prompt's state (the chat template renders a reply anew on the next turn). Snapshots in card memory every 2,048 tokens.

Gates of 27 December on the build `5b478846` (same server binary, kernels, `serve.sh` and `live_test.py` as the live one, which differs only in the launcher; that build is deleted; scripts `swarm/live/`, logs `swarm/live/log/final_*`):
- `live_test.py` PASS; the old release's `live_test.py` also PASS against the new server.
- Exact against the certified bench engine at 118,000 tokens: 0 chats differ at 1, 4, 8, 16, 30 at once (35,872 tokens). Parked against not parked: 0 of 18 answers differ (also after a restart), 0 of 4 long answers differ.
- Over HTTP, per chat, with heat pauses: 338 (1), 94 (4), 62 (8), 46 (16), 29 (30) tok/s. A step with 30 chats 20 ms, as in the bench. 118K: first read 160 to 180 s, parked in 0.55 to 0.94 s, back in 0.47 s.
- After the cutover, on the live build `8b0dc9d6`: `vegajet-qwen4` on port 8090 ready, `live_test.py` PASS, stopped with SIGINT, UE 0 and DE 0. The server is NOT running; start it with `vegajet-qwen4`.
- Fans: until 27 December the MI50 blower was capped at 20 to 40 % (swapped with the case fans, fixed that day, `/etc/workstation/FANS.md`). Retest 27 December 14:3x (live build, 30 s steps, logs `swarm/log/retest.log`): over HTTP 325 / 128 / 76 / 52 / 32 tok/s per chat at 1 / 4 / 8 / 16 / 30, 0 differ; bench with pauses 32.5 (30x1), 52 (16x1), 92 (8x4). Heat pauses still happen at 82 C (36 % of the time at 30 chats). The bench run tripped the hidden VrMem1 guard at 14:35:12 (raw 128, limit 128) and the queue went on hold; the engine heat guard does not watch that sensor. Hold released with the owner's yes. Steeper blower curve (100 % from 53 C, not saved): bench unchanged (30x1 32.1, 16x1 52, 16x2 52.3 with pauses), HTTP 32 at 30 chats; VrMem1 peak 125 of 128.
- VmSwap 0, host memory 22.6 GB, UE 0 and DE 0 on all cards. Park folder 0700, files 0600.
- Turbo over HTTP works (other words, as expected). The slow 4x4 turbo run repeats: 148 to 153 against 160 to 163 tok/s exact, because about 79 % of the drafts hold instead of 88 %. So Turbo is not recommended for few chats (log `swarm/log/turbo44.log`).

Known: pi's entry `vegajet-qwen4` in `~/.pi/agent/models.json` still says `contextWindow` 32768. With `--park-dir ""` a long chat pushed out of the card cache is read again.

## Newest swarm version, 27 December (test program, not a server)
Branch `qwen4/swarm-attn` in `swarm-attn/`, program `vj_q4_swarm_final`, quality program `vj_q4_gate_final`, modules `k10`, all in `/srv/dev-bulk/builds/qwen4-swarm/attn/`. Start: `swarm/final_run.sh NAME "why" "PLAN"`. Safety tag before the sprint: `swarm-anchor-20261226`.

Tok/s for each chat at 118,000 tokens, WITHOUT heat pauses, averages of warm runs without disk reads (logs cert1, cert2; "old" = the version of 26 December, same load as cert1):

| Chats x words a step (drafts + 1) | old | exact (default) | turbo | slowest chat, exact / turbo | step ms, exact / turbo |
|---|---|---|---|---|---|
| 30x1 | 48.0 | 51.7 | 54.9 | 51.7 / 54.9 | 19.41 / 18.35 |
| 30x1, 60 s | not run (46.3 with the original weights) | 48.1 | 51.4 | 48.1 / 51.4 | 19.99 / 18.77 |
| 16x1 | 71.8 | 73.6 | 77.4 | 73.6 / 77.4 | 13.67 / 13.02 |
| 30x2 | 43.4 | 52.6 | 55.8 | 46.6 / 52.4 | 34.2 / 32.7 |
| 20x2 | 64.0 | 70.2 | 74.4 | 68.0 / 73.2 | 21.8 / 20.6 |
| 16x2 | 77.0 | 82.1 | 86.9 | 77.1 / 81.5 | 20.2 / 19.2 |
| 8x2 | 105.7 | 107.5 | 111.9 | 97.8 / 104.3 | 15.4 / 14.9 |
| 8x2 with copied drafts (Suffix) | 109.0 | 111.8 | not run | 101.7 | 15.6 |
| 8x4 | 113.1 | 112.8 | 113.0 | 93.7 / 97.3 | 16.7 / 14.8 |
| 4x4 | 157.7 | 160.4 | 143.8 and 160.5 | 145.9 / 145.7 | 15.3 / 14.5 |
| 1x1 | 161.0 | 163.5 | 171.3 | | 6.09 / 5.82 |
| 1x4 | 306.2 | 301.7 | not run | | 9.98 |

NOT reached: 70 at 30x1, 80 at 20x2 and 30x2, 105 at 16x2. 8x2 is 107.5 on average (106.2 to 109.1), below the wanted 109 without copied drafts; 4x4 is 160 against the wanted 163, the old version gave 158 in the same load.
With heat pauses the real speed is far lower, see `swarm/mri/qwen4-swarm.html`.
Those speeds with heat pauses are out of date: until 27 December the GPU blower ran at 40 % at most because two fan outputs were swapped in software (`/etc/workstation/FANS.md`). Now fixed. The speeds without heat pauses are the ones to compare; repeat the 60 s runs before drawing conclusions about heat or lower clocks.

Exact: 106,992 tokens compared, 0 differ (cert1); saved chats 4 of 4 with 0 bytes different; with drafts the same text as without in 30 of 30 tasks.
Turbo = `VJ_Q4_GDN_HALF=1` (linear state in 16 bits) + `VJ_Q4_ATTN_BUDGET=512` (sparse attention reads 512 of 2,048 tokens). It writes other words. Strict check, exact -> turbo: next token on fresh text 66.01 -> 66.23 %, on text from the context 93.96 -> 94.08 %, facts 30 -> 30 of 30, code lines 24 -> 27, free programs that pass their tests 21 -> 22 of 24, calculations 6 -> 6 of 6; with drafts and rollbacks 21 -> 22 and 6 -> 6. Small samples: no damage seen, not a proof of equality.

New and on: row owners (`VJ_Q4_ROW_OWNER=9`), tiles of ten rows, drafted linear state in one launch (`VJ_Q4_GDN_CHECK=2`), wide expert window (`VJ_Q4_MOE_WIDE=1`), word table in private memory.
Leaving out expert layers reached 73 tok/s at 30x1 but damaged the model (next token 66.0 -> 52.7 %) and was taken out, see `lanes/DEAD_ENDS.md`.
Quality of any lossy change: `STRICT=1 swarm/gate3.sh NAME "- SWITCH=1"`. The old gate alone is not enough.
Steps grow from 19.4 to 20.0 ms in the first 30 seconds because the chats drift apart and use more different experts (85 -> 105), not because of heat or clock.
Next ideas: split shard block 16 by rows (ESTIMATE 0.5 to 0.9 ms); W4 repacking of the weights (owner: not in this sprint).

## Swarm version of 26 December
Branch `qwen4/swarm-attn` in `swarm-attn/`, program `vj_q4_swarm55`, modules `k7`, both in `/srv/dev-bulk/builds/qwen4-swarm/attn/`. All switches: `swarm/ablit1_run.sh`. Run it only through `lanes/bin/gpuq run --desc ...`.

Goal: 20 to 30 chats with about 118,000 tokens at 100 tok/s each. NOT reached. Tokens a second for each chat, without / with heat pauses:

| Chats | Original weights (log full1) | Abliterated (log ablit1) |
|---|---|---|
| 4, three drafts | 153 / 116 | 163 / 114 |
| 8, three drafts | 115 / 50 | 112 / 51 |
| 8, one draft | 111 / 61 | 109 / 61 |
| 16, one draft | 77 / 42 | 77 / 37 |
| 20, one draft | 64 / 35 | 64 / 28 |
| 16, no drafts | 71 / 35 | 72 / 47 |
| 30, no drafts | 48.5 / 17 | 48 / 28 |
| 30, no drafts, 60 s | 46.3 / 21 | not run |

Runs of 5 seconds: the numbers with pauses depend on how warm the cards were. Same words again in both logs: 56,065 and 29,984 tokens compared, none differ. The two weights write different texts, so compare words only within one of them.

At 1,282 MHz the speed with pauses was higher over 60 s (original weights): 30 chats 21.7 -> 31.9, 16 chats 34.9 -> 54.0, 8 chats with one draft 58.6 -> 87.4.
First runs after loading are slower; compare later ones.

30 chats, 19.95 ms on the cards (log full1): experts 4.8, linear attention 3.9, full attention 3.3, stream mixers 2.9 (floor 0.2), exchange 2.7, router 1.1.

Saved chats: `tools/q4/q4_park.hpp`. 118,144 tokens to the SSD in 0.5 s, back in 0.45 s, exact. Files hold chat text, unencrypted, readable by the owner only. Test files: `/srv/ai/work/qwen4-park`.

## If somebody goes on
1. Possibly 1,282 MHz for long work (only on request).
2. Mixers: 2.9 ms against 0.2 is the largest gap. Small rewrites are used up (lanes/DEAD_ENDS.md), it needs another structure.
3. Growing steps: explained above.
4. Read `lanes/LEARNINGS.md` and `lanes/DEAD_ENDS.md` first. Lanes: `lanes/ds_climb.sh mix|moe` (DeepSeek through opencode); delete `lanes/STOP` before.

## Where things are
- Measurements: `swarm/mri/qwen4-swarm.html`, raw logs `swarm/log/`, exporter `swarm/mri/export.py`, history `swarm/TRIALS.md`.
- Backup: `swarm/backup.sh` writes to `$HOME/Archive/qwen4-swarm/` (source history, kernels, logs, live install, checksums; no weights; same PC).
- The old live version `ccb80696` cannot start any more once the original weights are gone; the engine is the same.
