# Prompt for the next session — Ornith q36 MTP real-OMP qualification

Copy everything between the rules into a fresh clean-mode session.

---

Work in `$HOME/local-ai`. Read these first, in this order — do not re-derive what they already establish:

1. `.omp/handoffs/2026-11-15-d40a54-ornith-mtp-omp-qualification.md` — state, evidence, blockers, traps (§8 lists the
   five edits made after the handoff was written).
2. `.omp/diagnoses/q36-prefill-hang.md` — the intermittent prefill stall. **UNRESOLVED**, not reproduced in 10
   instrumented runs; the decision table there tells you what the next occurrence means.
3. `results/ornith-external-source-comparison-d40a54.md` — pinned external commits and eight ranked probable
   improvements with our paths, prerequisites and bounded tests.
4. `results/ornith-mtp-omp-qualification-d40a54.md` — completed / failed / not reproduced / **not run**, stated
   separately. Read §8–§10 for the newest edits.

**The question you are answering.** Does the existing MTP head beat no-MTP **in a real installed-OMP session** at
~22–30K occupied context? Nothing so far answers it: the depth-1 arm never ran. Do not inherit any claim that MTP
helps. The 36.1 t/s figure is a single-request *sampled-harness* number at 23.8K — it is **never** OMP throughput.
65 t/s is OPEN and nothing in the package reaches it.

**Base decoder is CLOSED.** Preserved build `run/immutable-binaries/strata-STAGELOG-ACT-13bd62a4`
(sha256 `13bd62a421bc9bc959b5304a3f902f40c81a85de47b2323d3eb813f4746c07bc`), mode 555 (a 444 copy cannot execute),
with `STRATA_Q36_GQA_ORDERED=1` (g16/t16), `STRATA_Q36_MOE_OUT_4K=1`, `STRATA_MMVQ_ROWS` at default (2 is a
measured 2.9 % regression), `--max-context 262144 --layer-split 25 --chunk 1024`. Fallback config
`configs/serve-mtp0.json`; candidate `configs/serve-mtp1.json`; they differ only in `--mtp` (a guard now enforces it).

**First action — one command, and it needs the cards:**

```bash
cd $MNT/coding/projects/ornith-prefill-68222e
OUT=$HOME/local-ai/results/runs/$(date -u +%Y%m%dT%H%MZ)-<your-session>-ornith-window \
  bash gpu-window.sh
```

It fails closed unless there is no `run/NO-GPU-STOP`, no `run/TRIPPED`, both cards at exactly 150 W, zero
`/sys/class/kfd/kfd/proc` entries, and it holds `run/gpu.lock` once for the whole window. Then it runs, each bounded
with its own evidence: hash re-verification → paired real-OMP arms (mtp0 vs mtp1) with pooled analysis → correctness
(2 seeds × 2 lengths × greedy/temp, plus warmup→draft, greedy→sampled, diverging prefix, **cancellation**, **output
limit**) → depth-0 vs depth-1 profile with **per-phase attribution**. Read its `summary.md`.

**Then, in this order:**
1. Record the run with `scripts/bench_record.py` (start/result/finish — the window prints the exact commands).
2. Decide promotion **only** from the pooled numbers (total generated ÷ total inclusive decode, per arm). If the arms
   diverge in occupied context, tool sequence or task completion, say so and do not present an unmatched pooled rate
   as an MTP speedup. A faster arm that fails the coding task is not an improvement.
3. Only if depth 1 wins: implement the one profile-supported change. The candidate is in the comparison doc —
   `pth_dec` shares one K/V tile across R = QMAX·G query rows while our `q36_ordered::part<Group,Tile,Parts>`
   (`src/qwen35/attention_ordered.cuh`) launches one block per query row, so a 2-row verify stages each K/V chunk
   twice. Add `ROWS` behind a default-off flag, gate on greedy parity 128/128 + identical sampled ids + falling
   attention ms/pass. Do **not** port the int8 KV layout or vLLM buffers. Do not go to depth 3.
4. Re-run the window with the new build; keep the old binary preserved for rollback.

**Hard constraints.** One GPU owner at a time; 150 W; all five guards; no clock/voltage/fan/firmware changes. Never
start GPU work while another session holds the cards. Speed runs carry no `STRATA_Q36_STAGE_LOG`/`PREFILL_PIPE`/
`SPLIT_MMQ`/`DTIME` (the window asserts this). Never present the sampled-harness number, a projection, or an external
model's number as OMP throughput. Do not transplant the 35B MTP head; do not copy code from `reinstinct` or
`ornith-mtp-gfx906` (no licence); do not assume another project's flags work in Strata.

**Traps that already cost this project time.**
- `cmake --build … | grep …` hides the exit code — it once left an old binary in place while looking successful.
  Capture to a file, check `rc=`, then confirm the new sha256 **and** a new string in the binary.
- First run after a rebuild loads in ~155 s instead of ~40 s (HIP kernel-cache JIT) — never time that run.
- `timeout N flock … BIN` kills the wrapper, not the engine: use `setsid` + process-group kill.
- Effective OMP sampling was **greedy** (`temperature=0`, client-sent) in the last run, so the sampled MTP path was
  never exercised. `harnesses/omp-qual.ts` now sets `temperature:0.6, topP:0.95, topK:20` in
  `Settings.isolated({…})`. **Client hop VERIFIED offline** (no GPU): against `harnesses/mock-endpoint.py` the client
  put `temperature=0.6 top_p=0.95 top_k=20` on the wire on 3/3 requests, and a keys-removed control put none of them
  on the wire — so the keys are right and causally responsible (evidence
  `$MNT/coding/projects/ornith-mtp-qual-d40a54/evidence/client-hop-sampling/`). **What is still unverified is the
  engine hop**: the first real request must print `strata-q36 SAMPLING request=N … temperature=0.6 top_k=20
  top_p=0.95`. If it prints `temperature=0` despite that, stop and investigate the serve front end — do not merely
  swap to the dotted `'model.temperature'` form. `harnesses/omp-qual.ts` also sets `reasoning: true`; the client then
  sends `reasoning_effort:"minimal"`, which `serve/frontend.py` maps to `enable_thinking: False` (both hops verified
  offline; template behaviour still a GPU-window observation) — both arms must use this driver, and never shorten
  reasoning in one arm only.
- `results/runs/20261115T2040Z-…/arm-mtp1-rep1/` contains no evidence (1 message_end, zero assistant messages, empty
  serve.log, dead pid): its `ABORTED.md` says so. Never read it as a failed depth-1 arm.
- Keep `python3 scripts/check_all.py --session <id>` passing. It currently reports `GOLDEN STALE` from a heading
  another session lost (1ba150) — not your work; do not weaken the validator.

**Deliver at the end:** both configurations (no-MTP fallback + MTP only if it wins), the matched OMP numbers with the
measured speedup or an explicit "no speedup measured", immutable binaries + source hashes + rollback, the refreshed
ZIP with reproducible setup, and remaining limitations including the unresolved hang. Mark anything unmeasured as
NOT RUN — never complete.
