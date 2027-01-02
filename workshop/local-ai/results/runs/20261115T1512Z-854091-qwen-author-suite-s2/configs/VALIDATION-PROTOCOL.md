# Authoritative validation protocol — Qwen27B Castagna (session 854091, 2026-11-15)

FROZEN after final plan audit. Any implementation change before execution invalidates this
protocol and requires a new CPU-only audit (per superseding user instruction 2026-11-15).

## Candidate identity

- Source: castagna-veloce 3483d462715d61f21ed5877836be35a724446359 (clean)
- Patch: 0001-p2p-init-diagnostics (isolated tree
  $MNT/coding/projects/qwen-mi50/source-isolated/repo, allreduce.cu +29/−5,
  opt-in GGML_CUDA_AR_DIAG=1). Diagnostic only; no behavior change when unset.
- Build: build-diag/ compile-only HIP (Release, gfx906, GGML_HIP, GRAPHS, FA, NCCL),
  matching CMake cache flags of the proven baseline build.
- Runtime: exported ROCm 6.4.4 ($MNT/h/ai-runtime-work-59afbb/rocm-6.4.4) via start-native.sh.
- Models (sha256 recorded in provenance/source-provenance.txt):
  Q4_K_XL 3f227079…, MTP 50d9ce5a…, mmproj cbb841a9… (not used unless VISION=1).
- Baseline/rollback: existing validated layer+MTP2 profile (start-native.sh, unpatched
  engine). Every measurement below is one pass; on failure, evidence is preserved and the
  stage ends incomplete. NO retries, NO parameter changes mid-window.

## Preconditions (checked, not assumed)

1. d40a54 has sent explicit "cards free" (KFD clear, VRAM ~20 MB/card) — recorded in STATUS.md.
2. Guard heartbeat <120 s fresh; no TRIPPED, no NO-GPU-STOP latch.
3. Both cards at 150 W cap (burst ≤3 min per stage; sustained stages at 100 W — see budget).
4. Lease: start-native.sh takes run/gpu.lock itself; NEVER wrap in external flock
   (nested-flock trap, d40a54 msg ce34512f).
5. bench_record.py wraps the whole window (one run id; stages recorded as notes).

## Stages (single pass, in order; wall clock budgeted)

### S1 — P2P init diagnostics launch (tensor, MTP2, GGML_CUDA_AR_DIAG=1) — ≤3 min @150 W burst

- Command: `QWEN_SPLIT=tensor QWEN_MTP=1 QWEN_TRACE=1 GGML_CUDA_AR_DIAG=1 start-native.sh`
  (port 8092), wait /health ok, send ONE 20-token greedy request, read server.log stages
  (capability/enable/inbox_alloc/flag_alloc/flag_zero/device_sync), then SIGTERM own group.
- Pass: server reaches healthy; log contains stage= lines; transport line recorded.
- Fail: any hang >60 s post-load, missing stage lines, guard trip → preserve evidence, end run.

### S2 — Author 20-prompt suite, layer+MTP2 (validated rollback profile) — ≤6 min @100 W sustained

- Command: `author_suite_native.py <outdir> --split layer --mtp 2 --release-token <token>`
  under bench_record.py; 20 hash-verified payloads, greedy/200max/cache-off/thinking-off.
- Budget: startup ≤110 s + 20 requests × ≤65 s each, hard total 340 s; PARTIAL stop at
  budget (never extend at higher power).
- Pass: 20/20 responses saved, summary.json status COMPLETE; record author_convention_tps
  Pass/fail criterion for THIS run: COMPLETE suite recorded (the number is evidence, not a
  gate — gap analysis is post-run CPU work).

### S3 — Fresh-fixture real-OMP acceptance arm, layer+MTP2, 262144 configured ctx — ≤5 min @100 W

- Fixture: copy fixtures/fixture-f1-config-merge/ to isolated workspace; pre-test MUST show
  5 failures/8 (recorded). Server: start-native.sh with -c 262144 (env QWEN_CTX=262144 —
  verify launcher passes it; if the launcher hardcodes 65536, this stage ABORTS before load
  and is recorded as BLOCKED_launcher-context, not silently degraded).
- OMP run via omp_real_native.py against the fresh workspace; normal sampling, tools on.
- Pass: pre-test failing (5/8) → observed edit tool call changing config_merge.py →
  post-test 8/8 PASS, no fallback model; record occupied context per turn.
- Fail: no edit, tests still failing, fallback, or crash → run ends, evidence preserved.

### Total window: ≤15 min GPU time. Hard deadline: 20 min from lease acquisition →
cleanup regardless of stage. Abort conditions: guard trip, junction ≥90 °C, VR ≥80 °C,
tach loss, host MemAvailable < reserve, any hang >120 s.

## Cleanup and handback (immediate, before analysis)

1. SIGTERM own process groups only (controller does this; verify with pgrep -f castagna/
   llama-server owned by this session); never touch peers, guards, or shared services.
2. Verify: no KFD processes (pgrep -af 'llama-server|strata' scoped to own pids), VRAM
   ~20 MB/card via sysfs mem_info_vram_used, lease file released (flock free).
3. Post "GPU free — 854091" in STATUS.md GPU row + peer message to d40a54 with the
   verification evidence. Only then begin analysis/reporting.

## Coverage vs plan

- Author reproduction benchmark: S2 (exact corpus/settings; aggregate per author convention).
- Real OMP acceptance: S3 (fresh fixture, normal sampling, 262144 configured).
- P2P root-cause diagnostics: S1 (the plan's Phase 2 experiment 2, minimal form).
- NOT covered in this window (explicitly deferred): MTP depth sweep, transport latency
  matrix, GDN profiling, long-context ladder beyond S3's turns, vLLM contender. These
  require separately authorized windows per the superseding instruction.

## AMENDMENT 1 (pre-acquisition, 2026-11-15 854091 — scheduling resolution per instruction §3)

d40a54 released the window (msg 012ff99b "CARDS FREE") while the patched HIP build is still
compiling (build-diag, ~115/370). Resolved conflict BEFORE acquiring the GPUs:
- This window executes S2 then S3 with the BASELINE engine (validated rollback profile).
- S1 (P2P diagnostics, patched engine) is BLOCKED_build-not-ready and requires a separately
  authorized window when the patched build completes. It is NOT silently omitted from
  coverage; it stays BLOCKED in CHECKLIST.md.
- Stage order S2 -> S3; caps: both stages are sustained (>3 min) => 100 W policy cap
  (launcher preflight amended to accept exactly 100 W or 150 W, both policy values).
- The CPU build is SIGSTOPped during GPU stages to keep measurements clean, resumed after.
- Post-window cap restored to 150 W (the pre-window standing state d40a54 verified).
