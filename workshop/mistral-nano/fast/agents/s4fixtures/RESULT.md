# Track 4 Golden Fixture, Semantics & Reuse Audit (`s4fixtures`)

Strictly offline CPU-only audit. `VJ_ALLOW_GPU=0`. No subagents, GPU, `gpuq`, builds, or edits to `P`, `B`, or `R`.

## 1. Golden Release & Track 4 Benchmark Artifacts (`R=/srv/dev-bulk/builds/m5n/release`)

- **Golden git tag / commit:** `nano-swarm-golden` -> `3254e2a4c279237f067574639209ef4ae485df14` (documented in `P/tools/m5n/HANDOFF.md` at `3254e2a4`).
- **Installed release banks & manifests (read-only):**
  - Q8: `/srv/dev-bulk/builds/m5n/release/work/n32sparse/vj_m5n_engine` (972,456 B, sha256 `85eda50e4d4d5cf1a8c9496b0cb456f3a6e122672356aefd4faa0ae928a4d282`), `SHA256SUMS` (117 entries). Rebuild copy: `R/work/n32sparse.rebuild.drYRJ1Nz`.
  - Turbo (`M5N_INT8_ROWS=1`): `/srv/dev-bulk/builds/m5n/release/work/n32sparse-i8/vj_m5n_engine` (973,032 B, sha256 `bb5d6d78cb8baf67d2d794d3bd5abb1dc42333aba5f1f5b03374be613777c502`), `SHA256SUMS` (119 entries). Rebuild copy: `R/work/n32sparse-i8.rebuild.DVqIuykx`.
  - Historical baseline banks: `R/work/n32bank`, `R/work/n32select`, `R/work/n32turbo`.
  - Draft map (65,536 unique IDs in `[0, 262144)`): `/srv/dev-bulk/builds/m5n/release/work/wave/freq64.ids` (383,137 B, sha256 `722075a09294b575d6756728bfefcf968f08ea4af7989f7709bb006bbbd7de6b`).
  - Benchmark host (`focus`): `/srv/dev-bulk/builds/m5n/release/work/goal130/focus` (source: `R/work/goal130/focus.cpp`), wave kernel set: `R/work/goal130/fullset` (121 `.co` files; cross-checked by `R/work/goal130/checks/sparse/binary.py`).
  - Model weights: `/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf`.
  - Golden Wave 7–9 evidence:
    - `R/work/goal130/sparse7.log` (+ `.jsonl`, `.txt`, `.kl`, `.buckets`, `.steps`, `.stage`), `lex8.log`, `map9.log`.
    - Consolidated summaries: `R/work/goal130/deliver/raw-summary.txt`, `scoreboard.md`, `rails.txt`, `final.kl`, `post-share.kl`, `trace-sha256.txt`, `trace-share.log`, `final-check.log`, `live.sha256`.
    - Live 10-client Pi proof: `R/work/goal130/live/{final.log,final.jsonl,retry.log,clients.py,start,run,turn1.json,turn2.json}`, audit `R/work/goal130/checks/live/AUDIT.md`.
    - Release audit: `R/work/goal130/checks/release/AUDIT.md` (0 P0 / 0 P1).
  - C=8 prior artifacts: `R/work/diag/finish.log` (lines 869+: `GROUP 8`/`GROUP 10` at 80 tokens, not 256) and historical `60b8abcc` table in `R/work/goal130/deliver/top-before.md:19-20`. Note `sparse7.log` contains **only C=10** (`ARMGO 250007`, `143479`, `8183`).

## 2. Exact Release Launch Flags & Build-Flag Trap

- **Production launcher** (`/srv/dev/projects/m5n-fast/tools/m5n/nano-swarm:1-21`, verified by `R/work/goal130/deliver/verify.py`):
  - `gpuq run --cards 0,1,2 --power-cap 175 --max-sec 1800 --wait 30 --stop-on-disconnect`
  - Unsets: `M5N_PRIVATE M5N_MEASURE M5N_REPLAY M5N_REST_INT8 COLD_START`
  - Exports: `M5N_SESSION_DIR="$PWD/{sessions|sessions-turbo}"`, `M5N_STACKED=1`, `M5N_FAST_READ=1`
  - Command: `python3 -B ../../src/tools/m5n/nano.py serve --profile {q8|turbo} --swarm --independent --retain-two --share-prefix --metrics --wide-verify --draft-map ../wave/freq64.ids --depth 2 --engine "$PWD/../{n32sparse|n32sparse-i8}/vj_m5n_engine"`
  - Which invokes engine (`P/tools/m5n/nano.py:150-187`): `--gguf <model> --devices 0,1,2 --shortlist 262144 --serve --spec mtp --prompt-cache 6144 --eos 2 --share-prefix --retain-two --draft-map ../wave/freq64.ids --wide-verify --max-k 2 --lanes 10`
- **Golden benchmark launcher** (`R/work/goal130/focus-launch:7`, `focus-check:1-12`, `focus-wave:8`):
  - `gpuq run --cards 0,1,2 --power-cap 175 --max-sec 640 --wait 120 --stop-on-disconnect`
  - Exports: `M5N_PRIVATE=$PWD/../production/fixture` (run from `R/work/ten100.xSt4H2` so `truth.i32` is in CWD!), `M5N_MEASURE=final`, `M5N_STACKED=1`, `M5N_FAST_READ=1`, `GOAL_DIR=${1%.jsonl}`, `GOAL_TURBO=1`, `GOAL_BASE_FUSED=1` (line `focus.cpp:4333` requires both set).
  - Command: `"$W/focus" --kernels "$W/fullset" --gguf "${model[0]}" --devices 0,1,2 --shortlist 262144 --serve --spec mtp --prompt-cache 6144 --eos 2 --wide-verify --draft-map ../wave/freq64.ids --retain-two --share-prefix --max-k 2 --lanes 10`
- **Critical rebuild flag difference (`m5n-fast` vs `3254e2a4`):**
  - Release rebuild flags (`R/work/goal130/deliver/rebuild.sh:2-7`): `JOBS=2 M5N_PACKED=1 M5N_FUSED_ROWS=1 M5N_MATCH_N32BANK=1 M5N_STACKED_SELECT=1 M5N_PACKED_SCORE=1 M5N_FULL_CHUNK=1` and `M5N_INT8_ROWS={0|1}` (no `M5N_FAST_ARENA`).
  - Current `P/tools/m5n/build_engine.sh:90` **unconditionally appends `-DM5N_FAST_ARENA`** when `M5N_PACKED=1`.
  - Under `M5N_FAST_ARENA`, `P/tools/m5n/vj_m5n_engine.cpp:433,4820-4821` hard-sets `kCtxCap = vm::arena::rows` (4×512K = 2M) and `die()`s on `lanes != 4` or `M5N_PRIVATE`!
  - Release binaries do **not** contain `M5N_FAST_ARENA` (`strings R/work/n32sparse/vj_m5n_engine` confirms `long swarm requires --serve --lanes 8 --spec mtp --chunk 32`; `grep -c M5N_FAST_ARENA R/work/goal130/focus.cpp` = 0).

## 3. Release `M5N_PRIVATE` Semantics & Fixture Files

In `P/tools/m5n/vj_m5n_engine.cpp:5027-5307` and `R/work/goal130/focus.cpp:4055-4642` (non-`M5N_FAST_ARENA`):
1. Reads `$M5N_PRIVATE/private.bin` as `lanes` back-to-back records of `<uint32 n><int32 ids[n]>`. Requires `n > Engine::boundary (249984)` and `n + 64 <= e.ctx_rows (250880)` (`vj_m5n_engine.cpp:437,5032`; `m5n_retained.inc:15`).
2. **Lane 0** restores `$M5N_PRIVATE/only.prefix` with `e.full_fixture = true` and `e.layout()` (all 57 planes at `249984` rows, including full MTP KV/ikey rather than ring `mtp_cache`; `m5n_retained.inc:124-139`).
3. **Lanes 1..N-1** call `e.clone_prefix(q.ids)` (`m5n_retained.inc:53-102`), copying shared prefix KV/ikey + GDP/MTP slot state on-device **only if** the first 249,984 tokens match lane 0.
4. `M5N_MEASURE` modes differ between `P/tools/m5n/vj_m5n_engine.cpp` and `R/work/goal130/focus.cpp`:
   - `teacher` (both): requires `test.size() == 10`, reads `./truth.i32` (640 `i32` lane-major `[10][64]`), writes `teacher{10,20,30}.f32` (`P:5126-5193`).
   - `final` (`focus.cpp:4230-4469`): **diverges from `P`**. Runs byte-checked teacher w=1/2/3 (`folder/teacher{1,3}.f32`), `ARMGO 250007` 256-token cohorts, `RECALL {1,3}` from `../packed/one/recall.bin` (`max_new=844`), fixed M20/M30 wall/profile, then `143456` and `8160` prefixes read from `../packed/lane0.prefix`.
   - `final` (`P:5194-5201`): only runs `serve_lanes(..., max_new=64)` for depths `{0, 1}`, then falls through to `pi`.
   - `recall` (both): reads `$M5N_PRIVATE/recall.bin`, replaces tail after `boundary=249984`, sets `max_new=844` (`P:5296-5304`).

Verified fixture files & hashes (all read-only):

| Absolute Path | Size (B) | Format / Content | SHA256 |
|---|---:|---|---|
| `/srv/dev-bulk/builds/m5n/release/work/production/fixture/only.prefix` | 3,193,651,256 | `PrefixFile` magic `0x4e414e4f50584601`, `n_tok=249984`, `n_planes=57`; hardlinked (`nlink=2`) to `R/work/sprint/read.prefix` | token prefix `6687561ba7bbab94bff4b5906adb806b7d2f0e168ecd41e03b7b9b595c1a9e79` |
| `/srv/dev-bulk/builds/m5n/release/work/production/fixture/private.bin` | symlink | `-> ../../packed/one/private.bin` | — |
| `/srv/dev-bulk/builds/m5n/release/work/packed/one/private.bin` | 10,000,312 | 10 lanes, lens `[250007,250008,250007,250006,250008,250007,250007,250006,250006,250006]`; **1 shared** 249,984-token prefix (`6687561ba7bbab94`), **10 distinct** 22–24-token prose tails (`glaciers..mountains`) | `cc24d3be44527cc2b8c39955eff75611591b23f8809ae46e8b39b208a332f537` |
| `/srv/dev-bulk/builds/m5n/release/work/packed/private.bin` | 10,000,312 | 10 lanes, **10 distinct** 249,984-token prefixes + 10 distinct 21–24-token tails (cannot use `only.prefix` clone) | (not cloned; 10 distinct prefixes) |
| `/srv/dev-bulk/builds/m5n/release/work/cow/prompts.bin` | 10,000,312 | Same shape as `packed/one/private.bin` (1 shared prefix `6687561ba7bbab94`, 10 distinct prose tails) | — |
| `/srv/dev-bulk/builds/m5n/release/work/packed/one/recall.bin` | 2,040 | 10 lanes × 50-token tail (`prompt=250034`); **ALL 10 tails IDENTICAL** (bug/shortcut in `R/work/packed/one/recall.py:9`: `b=ids(q) if i==0 else b`) | `bb89ec701adef219d1bd762c733af8312fd8a226fbd8b32a904475da33236ab5` |
| `/srv/dev-bulk/builds/m5n/release/work/ten100.xSt4H2/truth.i32` | 2,560 | 640 × `<i4` lane-major `[10][64]` | `45c34e7f271ef95126364f559bd93f5f8b56de7f099e5b471ff7dd2f7c4ac2a5` |
| `/srv/dev-bulk/builds/m5n/release/work/diff8/fixture.ids` | 1,000,028 | 250,007 × `<i4`, first 249,984 match `only.prefix` (`6687561ba7bbab94`) | — |
| `/srv/dev-bulk/builds/m5n/release/work/packed/lane0.prefix` | **MISSING** | Referenced by `focus.cpp:4446,4454` for 143K/8K; no longer on disk | — |

## 4. Facts (30/30), Teacher 640 Logits, Matched Median 256, Session Restore

- **Facts (30/30):** Checked inside `private.bin[0][:249984]`: `AGENT_ID=conductor` at char 670, `m6_w4a8 | 70DC 74DC` at char 876,792. `recall.bin` tail asks for those three values with `max_new=844` (override prose instruction). Scoring checks lowercase substrings `('conductor','70dc','74dc')` after `[/THINK]` (`R/work/packed/one/score.py:16`, `R/work/goal130/live/clients.py:34`). In `sparse7.log`, `RECALL 1` (Q8) emitted 366 tokens on all 10 lanes and `RECALL 3` (Turbo) emitted 560 tokens on all 10 lanes (`cached=249984`, `prompt_tokens=250034`).
- **Teacher 640 logits:** Format is 640 records of `<i4 lane><i4 step><f32[262144]>` = `671,093,760` B each (`P/tools/m5n/teacher_gate.py:18-29`). Verified golden files (hardlinked where identical per `deliver/trace-share.log`):
  - Q8 ref/w1: `R/work/goal130/q8/teacher10.f32` == `idxwave/teacher1.f32` == `sparse7/teacher1.f32` (`a3df87ba53de37de40f93e09a742165af276cd61a07c89ad70b7447b2fc208b1`). Also `q8/teacher{20,30}.f32` (`54799164...`, `e734bfbe...`).
  - Turbo ref/w1: `R/work/goal130/whole/teacher3.f32` == `idxwave/teacher3.f32` == `sparse7/teacher3.f32` (`06f43465da8b928bf82f23bc5fc516ef7a505b84ab131bcbbd56699933b3bae9`). Also `turbo/teacher{10,20,30}.f32` and `whole/teacher{2,4}.f32`.
  - Golden `final.kl` / `post-share.kl` / `sparse7.kl`: `teacher1.f32 top1=638/640 mean_KL=0.000800194202 peak_KL=0.0277093892 max_abs=5.09709549 PASS`; `teacher3.f32 top1=634/640 mean_KL=0.00174686948 peak_KL=0.0569863416 max_abs=6.29409862 PASS`.
  - Note: `teacher_gate.py:57-61` defaults to `>=634/640, KL<0.005` (non-turbo). Track 4's stricter gates (`COMPACTION_ANCHOR.md` Sec 7: Q8 `>=638/640 KL<=0.001`, Turbo `>=634/640 KL<=0.003`) must be asserted explicitly!
  - Width 1/2/3 comparison runs against `sparse7/teacher{1,3}.f32` and `truth.i32` with `lanes=10` (do **not** pass `--fast`, which switches `lanes=4`!).
- **Matched median 256:** `P/tools/m5n/swarm_score.py:39-99` requires 10 unique requests, `lane` in `0..9`, `len(ids)==256`, `prompt>=250000`, `prompt+256<=250880`, `chunk==32`, `lanes==10`, `k_hist[3]==0`, `sum(k_hist)+accepted==255`. Rate is `255 * 1000 / decode_ms` (first token excluded as prefill); visible rate is `visible * 1000 / decode_ms`. `R/work/goal130/deliver/pool-raw.py` pools the 6 identical control repeats (`sparse7`, `lex8`, `map9`, `ARMGO 250007 {1,3} 2 5`).
- **Required session restore:**
  - Benchmark `only.prefix` is **required** to avoid 10×250K cold prefill (~30.6 s for 32K in live log; ~4+ min for 250K) and is digest-bound to `249984` tokens (`6687561ba7bbab94...`), 57 full planes (`e.full_fixture=true`), and `layout()` geometry (no `binding` string in `header[0] == 0x4e414e4f50584601`, unlike `snapshot` in `m5n_pages.hpp:164-165`!).
  - Production sessions: `R/work/production/sessions/` is empty; `R/work/production/sessions-turbo/` holds `nano-0.prefix` (178,334,168 B) and `nano-1.prefix` (188,761,176 B) only.

## 5. Memory, RAM & Disk Headroom (Live Snapshot)

- **VRAM (per MI50, rail `30.2 GiB/card`):** Golden `rails.txt` peaks are `28.351 GiB` (`step0..turbo`, `live/final`), `28.381 GiB` (`whole..sparse7`), `28.581–28.592 GiB` (`lex8`, `map9`). Headroom on `sparse7` = **`~1.82 GiB/card`** (any Track 4 concise LoRA / extra scratch must stay well under this).
- **Host RAM:** `62 GiB` total, `18 GiB` used, `44 GiB` available, `0 B` swap used (`VmSwap == 0`).
- **Disk:** `/srv/dev-bulk` = `229G` size, `220G` used, **`8.9G` free (`97%`)** — only **`~3.9 GiB` above the `5 GiB` bulk floor!** `/` = `55G` free (`94%`). **Do NOT copy `only.prefix` (2.97 GiB) or `teacher*.f32` (640 MiB each) into `/srv/dev-bulk`!** Any new teacher comparison should either stream/delete inside a bounded tmp file or compare on-the-fly in memory (`focus.cpp:4275` pattern) instead of saving 3 × 640 MiB = 1.92 GiB per arm.

## 6. Comparison: `B/pi-fixture` & `B/path-a` vs Golden Release Fixture

| Aspect | Golden Release (`R/work/production/fixture`) | `B/pi-fixture` & `B/path-a` | Reuse with `only.prefix`? |
|---|---|---|---|
| Prefix tokens (249,984) | `6687561ba7bbab94...` (repo archive) | `8fc46093e0450575...` (Gutenberg 2600/1184, `manifest.json:8-11`) | **NO** — sha256 mismatch |
| Checkpoints | `249984` only (`only.prefix`); `lane0.prefix` missing | `8192`, `249984`, `524288`, `1047552` (`.ids`/`.txt` only; **NO `.prefix` >10 MiB in `B`**) | **NO** — no reusable snapshot exists |
| System prompt | `Nano long swarm` + `cwd=R/work/packed` | `Nano fast` + `cwd=B/pi-capture/project` (`manifest.json:5`) | **NO** |
| Lanes & arena | 10 slots × 250,880 (`kCtxCap=2,508,800`, non-`M5N_FAST_ARENA`) | 4 slots × 512K/1M (`arena::rows=2,097,152`, `M5N_FAST_ARENA`) | **NO** — incompatible ABI & `M5N_PRIVATE` rejected |
| Recall needles | `AGENT_ID=conductor`, `m6_w4a8 | 70DC 74DC` | Station/code facts (`Falcon/Amber/Opal` etc.); `249984.txt` has `conductor` only, `8192.txt` has none | **NO** |
| `B/path-a` role | Track 4 10-lane prose/recall/teacher | Track 3 concise-think study (`B/path-a/plan.py`: `think-{code,edit,batch}`, `C=1/2/4`, `low 3523`, `concise 0/.85`) | **Concept only** (prompt templates for testing Concise TTA on C=8/10) |

**Conclusion:** Zero snapshot reuse is possible between `B/pi-fixture`/`B/path-a` and golden `only.prefix`. Comparing against `3254e2a4` and `R/work/goal130/sparse7/teacher{1,3}.f32` **must** use the golden `6687561ba7bbab94` document (`R/work/production/fixture/only.prefix` read-only).

## 7. Safe Approach for Track 4 (`C=8,10` × `8K + 250K`, Genuine Private Tails, `30/30`, Zero Golden Edits)

1. **Build isolation:** Add an explicit build toggle (e.g. `M5N_FAST_ARENA=0` / `M5N_SWARM=1`) in Track 4's staged build dir (e.g. `B/swarm4/stage-{q8,turbo,turbo-max}`) so `M5N_PACKED=1` does **not** force `-DM5N_FAST_ARENA`. Keep `kLaneMaxLanes=10`, `kLaneMaxRows=30`, `kCtxCap=2508800`, and `R/work/n32sparse*` untouched. Verify `SHA256SUMS` + 1,737 protected hashes.
2. **Read-only golden reuse (0 GiB copied to `/srv/dev-bulk`):**
   - Pass `M5N_PRIVATE=/srv/dev-bulk/builds/m5n/release/work/production/fixture` (symlink to `packed/one/private.bin` + `only.prefix`) read-only for **250K** restore (`e.full_fixture=true`, lane 0 restores `only.prefix`, lanes 1..9 clone on-device).
   - For **8K (`8160` prefix + 22–24 tail = `8182–8184`)**, do **not** rely on missing `R/work/packed/lane0.prefix`. Either read the first `8160` `<i4>` tokens from `only.prefix` offset 24 (identical token source as `focus.cpp:4446-4447`) or from `R/work/diff8/fixture.ids`, and do a single fresh `prefill_lane(0, ...)` + `clone_prefix` to lanes 1..9 (`focus.cpp:4452`).
   - Run **both `C=8` and `C=10`** inside one warm `--lanes 10` load per profile (passing `group` of 8 vs 10 lanes to `serve_lanes`, as `focus.cpp:4314-4319` already supports), guarded by `vj heat-guard` and `175 W / 1140 MHz / <=30.2 GiB`.
3. **Genuine private tails & `30/30` recall:**
   - **256-tok prose benchmark:** `R/work/packed/one/private.bin` already has 10 genuinely distinct 22–24-token tails (`glaciers..mountains`) over the single restorable prefix.
   - **30/30 recall (important fix!):** Existing `R/work/packed/one/recall.bin` has **10 identical 50-token tails**. To test genuine divergent private tails at 30/30 without touching golden, generate a tiny (~2 KiB) staged `recall_distinct.bin` under `B/swarm4/` with 10 distinct wording/lane-tag tails (still starting from the exact `249984`-token `6687561ba7bbab94` prefix and asking for `AGENT_ID` + the two `m6_w4a8` hex codes `70DC 74DC`), pass via an env path or staged harness flag, `max_new=844`, and score all 10 visible answers after `[/THINK]`. For Concise `scale=0.85`, run the same `recall_distinct.bin` (plus optionally a small staged `think-{code,edit}` suffix file derived from `B/path-a/questions.json` re-encoded with the `Nano long swarm` system prompt for active `[THINK]` TTA).
   - **Teacher 640 verification without blowing the 5 GiB bulk floor:** Stream or compare logits in-process / reuse one rolling `640 MiB` scratch file (deleted after each width check) against read-only `R/work/goal130/sparse7/teacher{1,3}.f32` and `R/work/ten100.xSt4H2/truth.i32`, asserting Track 4 gates (`Q8: >=638/640 KL<=0.001`, `Turbo: >=634/640 KL<=0.003`, `Max: KL<=0.012` vs `sparse7/teacher1.f32`, plus byte-exact w=1/2/3 self-parity).
4. **One guarded warm comparison vs `3254e2a4`:** Load golden `R/work/n32sparse/vj_m5n_engine` (control) and Track 4 candidate sequentially on identical `M5N_PRIVATE=/srv/dev-bulk/builds/m5n/release/work/production/fixture` (`C=8,10` × `8K,250K`, 256 tokens, `score` via `P/tools/m5n/swarm_score.py` with `min_prompt=8160` for 8K and `250000` for 250K, cooldown `VrMem1 <= 118` between turns). Verify `0` mid-turn pauses, `<=30.2 GiB/card`, `0 UE/DE`, and `30/30` recall before any default launcher swap.

## Verification

- All checks executed read-only on CPU (`python3 -IB`, `sha256sum`, `grep`, `sed`, `git diff`, `ls`, `df -h`, `free -h`, `strings`).
- No files written outside `/srv/dev-bulk/builds/m5n/fast/agents/s4fixtures`.
- Deliverables: `/srv/dev-bulk/builds/m5n/fast/agents/s4fixtures/RESULT.md`.
- Note: No performance claims made.
