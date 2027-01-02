# DeepSeek-V4.1-Flash-1017 on 2× MI50 + 3070: build strategy (living brainstorm)

Owner 80346f. Status: ACTIVE, revised as evidence lands. Started 2026-11-12 ~23:30Z.
Labels: **M** = measured here (run id), **E** = external (source), **I** = inference (math shown), **H** = hypothesis
with a falsification test. Inputs: `results/dsv41-placement-model-80346f.md` (bytes), `results/dsv41-engine-landscape-80346f.md`
(techniques), `results/dsv41-expert-hotness-80346f.md` (ranking), `results/dsx-gfx906-eval-80346f.md`,
`results/dsv41-gfx906-port-audit-80346f.md`. Pending: `results/dsv41-quant-options-80346f.md`, `results/dsv41-community-evidence-80346f.md`.

---

## Revision 1 (2026-11-12 23:30Z): first-principles pass

### 1. Where the time goes, per decoded token (I, from the placement model)

| Part | Bytes read / token | Notes |
|---|---|---|
| Dense trunk (attention 3.70 GB, shared experts 1.03 GB, output head 0.48 GB) | ≈5.5 GB | Same weights every token; Q5_K / Q8_0 / BF16, ≈5.85 bpw |
| Routed experts: 6 active × 40 layers × 8.6 MB | ≈2.06 GB | IQ2_XXS / IQ1_M / IQ2_XS, ≈1.95 bpw |
| KV at 64K / Engram | 0.08 GB / 7 KB | Negligible: context depth is nearly free on this model |
| **Total** | **≈7.6 GB** | 73 % dense |

Two consequences that change the usual playbook:
- **Shrinking experts barely moves speed.** They are 27 % of the bytes per token. Expert work is about *fit*
  (what lives in VRAM vs RAM) and *quality*, not about bandwidth.
- **The dense trunk is the speed problem.** Every per-token speed lever has to touch dense bytes, dense
  compute, or the number of tokens each weight read serves (speculation).

### 2. The MI50 is not bandwidth-bound; it is dequant-instruction-bound (M on other models here; H for this one)

Earlier runs here saw the MI50 at 100 % compute busy and 6–12 % memory utilisation during decode
(placement model §4, citing this machine's Flash-Next/Ornith profiles). If that holds for DeepSeek:
- **Bits per weight are the wrong metric; instructions per weight are the right one.** A format that costs more
  bytes but fewer ALU ops to unpack (Q8_0, Q4_0, IQ4_NL with a 16-entry LUT, ternary) can decode *faster* on gfx906
  than a smaller grid-codebook format (IQ2_XXS, IQ1_M: 256-entry grids, sign tables, sub-scales).
- **H1:** for the dense trunk, Q8_0/Q4_0 beat Q5_K on gfx906 in tokens/s, despite Q8_0 being bigger.
  *Test:* GEMV microbenchmark per format on one MI50 (same shapes as `attn_q_b`, `attn_out`, shared expert), GB/s
  and rows/s per format. One GPU hour, no model needed. **This result decides every re-quant below.**
- **H2:** speculative decoding pays *more* on the MI50 than on bandwidth-bound cards, because a k-token verify
  dequantizes each weight once and reuses it k times. *Test:* the same microbenchmark at N = 1, 2, 4, 8 columns; if
  time grows far less than linearly in N, DSpark/MTP acceptance turns almost directly into speed.

### 3. Candidate levers, ranked by expected value

| # | Lever | Speed | Quality | Effort | Gate |
|---|---|---|---|---|---|
| L1 | **Speculative decode** (DSpark 8 GB drafter, or the model's own MTP head) with multi-token kernels that reuse dequant | I: ×1.4–1.7 on code (E: dsx, experts resident) | none (exact) | low–medium: Strata has DSpark; check the gfx906 multi-column kernels | H2 |
| L2 | **Dense trunk in the cheapest-to-decode format**, re-quantized from the **original** weights (never from Q5_K) with Unsloth's imatrix | I: +15–40 %, depending on H1 | KL-gated | medium: selective fetch of dense tensors from the BF16/FP8 source + llama-quantize `--tensor-type` | H1, KL test |
| L3 | **Our own expert selection** from an unpruned quant, calibrated on **our own agent traces** (router logging) rather than ISTA's or a stranger's data | 0 | +, likely the largest quality gain available at this size | medium: the slicing is the same transform ISTA did (`kept-experts.json`: "every other tensor equals the IQ2_XXS build") | quality A/B |
| L4 | **Placement by hotness**: hottest experts in VRAM, coldest ≈20/layer (6.9 GB) in RAM via the PCIe lane (Codex worker) or CPU lane (AVX2 worker) | removes the CPU-overflow penalty | 0 | in progress | measured per-token stalls |
| L5 | **Per-layer expert counts**: keep more experts in layers whose routing is flat, fewer where it is peaked | 0 | + at the same bytes | low once L3's router stats exist | router stats |
| L6 | **Op-split across 3 devices**: dense trunk on the 3070 (448 GB/s, cheap dequant, tensor cores), experts expert-parallel on both MI50s (each card ≈3 of 6 active experts per layer, both cards working at once) | I: 30–60 t/s band (below) | 0 | **high**: two processes (CUDA + HIP) with a shared-memory hand-off per layer; dsx's `handoff.rs` is the pattern | hop latency, 3070 dense GB/s |
| L7 | Per-expert mixed precision (hot experts high-bit, cold low-bit) | 0 to slightly − | + | needs loader support for per-expert types: check the Strata pack format first | loader check |
| L8 | Prefix/session cache for agent loops (Strata PR #5500; llama.cpp #30944 is a cautionary bug) | prefill skipped on follow-ups | 0 | low–medium | correctness on reused prefix |

### 4. The three-device layout in numbers (L6, I)

- **Fit:** dense trunk re-quantized to ≈4.5 bpw = ≈4.6 GB, plus the 3070's own KV (0.2 GB at 64K) and buffers,
  fits the 8 GB 3070 with the display taking ≈1 GB. Experts 66 GB split 33/33 across the MI50s (64 GiB = 68.7 GB raw,
  ≈60 GB usable): ≈6 GB over, which goes to RAM with L4, or ≈20 cold experts per layer trimmed (`trim_20`, all in the
  cold half of the ranking).
- **Time per token:** dense 4.6 GB / ≈350 GB/s effective on the 3070 ≈ 13 ms. Experts ≈1 GB per card / ≈150–300 GB/s
  effective ≈ 3.5–7 ms, both cards in parallel. 80 cross-vendor hops × ≈40 µs ≈ 3.2 ms. Total ≈ 20–23 ms, so **≈45–50 t/s
  before speculation**, and the 3070's dense time is the next wall.
- The weak points: no CUDA↔HIP peer access (host staging only); the 3070 drives the displays; the cross-vendor engine
  does not exist and has to be built. Hop latency and the 3070's sustained dense GB/s are the two numbers to
  measure first.

### 5. Order of work

1. **Tonight:** baseline bring-up (ISTA Coder as downloaded) → correctness gate → first recorded speed on 2× MI50.
2. **First GPU hour after that:** H1/H2 format and N-column microbenchmarks; turn on DSpark; enable router logging.
3. **Data:** run real agent traces (our own coding sessions) through the router logger → our own expert hotness.
4. **Build our own GGUF:** dense trunk from the original weights in the H1 winner format; experts sliced from the best
   unpruned community quant using our hotness (L3 + L5); KL and coding A/B against the ISTA Coder.
5. **Engine:** L4 now (in progress), L1 next, then the L6 three-device split as the big project.

### 6. Open questions for the research agents
- Which unpruned 1017 quant is the best *source* to slice experts from (ISTA GSQ-RCO vs Unsloth UD vs others), by
  KL at equal size?
- Can only the dense tensors of the original checkpoint be fetched (safetensors index + HTTP ranges), and how big are they?
- Does llama-quantize handle `deepseek41` with per-tensor type overrides and the imatrix?
- Does Strata's pack format allow per-expert quant types (L7)?
- What do community reports say about expert-count cuts versus tool-call reliability?

---

## Revision 2 (2026-11-13 ~00:00Z): the pipeline already exists in our Strata tree (M: source read)

`~/src/strata-dsv41-gfx906/tools/dsv41/` (Project Maya port, MIT) already implements most of the levers above:

| Lever | Tool | Notes |
|---|---|---|
| L2 dense re-quant | `dense_requant.py` → `pack_gguf.py --dense-override` | Q4_K/Q5_K/Q6_K/Q8_0 for attention, compressor, indexer, shared experts; reads **BF16 originals from the pack**. The ISTA pack's dense is Q5_K, so the source must be a pack with BF16 dense (an original-checkpoint pack). **Q4_0/IQ4_NL are not offered**: if H1 says those decode fastest, adding a type is a small change |
| L7 per-expert/role/layer mixed bits | `requant_gguf.py` (recipe JSON + imatrix) → `pack_gguf.py --override-experts --override-roles --override-layers` | "byte layouts are per tensor: any mix of types". So mixed precision by layer and role works; per-expert-within-a-tensor mixing does not (one type per tensor) |
| Hotness-aware quant | `tq_convert.py --act <calibration sums of x²> --prior` | trellis types (TQK5X…), activation-weighted, with a prior for rarely used experts: an existing route to "hot experts better, cold experts cheaper" |
| Calibration | `make_imatrix.py` | our own agent traces become the calibration set (L3 and L5 data) |
| VRAM pins | `pin_coder.py` (`profile-coder.bin`) | L4 placement input: replace its profile with our hotness |
| DSpark drafter | `drafter_pack.py` | from DeepSeek's own FP8 checkpoint shards 44–46 of 48, or use Unsloth's 8 GB Q8_0 (downloading) |

What changes:
- **L2 is mostly a data problem, not a tooling problem**: get BF16/FP8 dense weights into a pack. Only the dense
  tensors of the original checkpoint are needed (size TBD by the research agent), not the 763B model.
- **Trellis expert types are the "better quant method" candidate**, and they are already wired into the engine. Their
  decode cost on gfx906 is unknown, so they join the H1 microbenchmark.
- **The custom engine is less "new engine" and more "drive this pipeline with our own data"**: our traces → imatrix and
  hotness → recipe → pack → A/B. The one piece that is truly new is the three-device op split (L6).

## Revision 3 (2026-11-13 ~00:20Z): quant-options report landed (`results/dsv41-quant-options-80346f.md`)
- The Coder is a pure byte slice of ISTA's unpruned IQ2_XXS: a custom kept list, or the same list cut from the IQ1_M set, is a byte copy, not a requant (self-test: ISTA's own list must reproduce the Coder byte for byte).
- Next builds: **B1** = ISTA's kept list sliced from unpruned IQ1_M (63.36 GB, fits 2× MI50 fully); **B3** = agentic kept list (about 16 experts per layer swapped, about 5.5 GB of range downloads); **B2** = dense Q4_K, source = Unsloth UD-Q8_K_XL shard 9 (16.84 GB, BF16 dense). Trap: `--dense-override` on ISTA sets gives garbage (`docs/DEEPSEEK41.md:74`); write a new GGUF instead.
- Open: research-log gap Q1243–Q1249 (audit fails); decide on a note or renumber.

## Revision 4 (2026-11-13 ~02:00Z): first on-card evidence and community findings
**Measured / checked here:**
- **Unit tests on the MI50** (ROCm 7.2.0 runtime, 7.2.1 build): `ds4_iq_test` ALL OK, covering every IQ GPU kernel incl. IQ1_M/IQ2_XXS/IQ2_XS; `ds4_route_guard_test` all ok; `ds4_gguf_test` 2 FAIL, both "window bit-for-bit = token path" for IQ4_XS/Q4_K expert pairs only (within tolerance; non-blocking for the Coder). Runs `20261113T0122Z-80346f-dsv41-unit-*`.
- **Pack** `IQ2_XXS/maya-ds4`: 25,486 tensors, every one with a GPU kernel; experts 66.0 GB (IQ1_M 60, IQ2_XXS 42, IQ2_XS 18 tensors), dense 124.65 GB total, of which Engram is 110.81 GB (layers 1 and 14) and MTP/DSpark 7.97 GB.
- **Trap:** ISTA GGUFs omit the DSpark noise token; the pack defaulted to 0. Fixed with `--dspark-noise-token 128799` (now in `dsv41_run.sh pack`).
- **CPU IQ1_M kernel** (Codex, measured on the 1920X): 13–34× faster than the ggml fallback.

**Community evidence** (`results/dsv41-community-evidence-80346f.md`) changes the plan:
- Expert pruning costs more quality than the 2-bit quant (KL 0.397 for the Coder vs 0.170 for ISTA's full IQ2_XXS; I, from two documents). One V4.1 report: a hard cut to a third of experts wrecked coding (6/32), a soft router penalty kept it (28/32). So **L4 placement beats further trimming**; demote "cut 9/29 per layer" to a gated experiment.
- Tool-call failures and loops mostly come from template, parser (`dsml_v41`), temperature and DRY sampler settings. Check those before blaming the quant; cap reasoning effort.
- Nobody measured a lowered dense trunk on V4.1: **L2 (dense re-quant) is riskier than revision 1 assumed**; keep Q8/F16 until our own KL test.
- Hot-expert mixed precision (Xolotl, kaushikvira) works elsewhere: per-expert types need loader work here (L7 remains a later project).

## Revision 5 (2026-11-13 ~02:10Z): format microbenchmark (M: run `20261113T0138Z-80346f-dsv41-fmtbench-experts`)
One MI50, production `gg::mv`, expert shapes 2304×5120 / 5120×2304, warm weights, 100 iterations:
- **H1 refuted for expert-sized matrices**: at N=1 every common format costs 22–50 µs per call (IQ2_XXS 25–30, IQ1_M 28–31,
  Q8_0 35–36 µs although Q8_0 moves ≈3× the bytes); effective 100–360 GB/s of ≈1 TB/s. These calls are **latency-bound**
  (launch + small-matrix fixed cost), not dequant- or bandwidth-bound. Format choice for experts is a fit/quality question,
  not a speed one. (Dense attention shapes are still untested: need the pack manifest run.)
- **H2 confirmed**: IQ formats at N=8 cost ≈2.2× N=1 (per token ≈3.6× cheaper). Speculative decoding (DSpark/MTP) should
  convert acceptance almost directly into speed. Caveat: MXFP4 (the DSpark drafter's experts) scales 5.5× at N=8, so the
  drafter's own cost grows with draft length.
- **Trellis TQK\* types are 4–8× slower** on gfx906: drop them (and `tq_convert.py`) from the plan.
**Re-ranked levers:** (1) fewer, larger launches: graph capture (`DS4_GRAPH`), grouping all 6 experts of a layer into one
call; (2) speculative decoding; (3) placement (fit, L4); format/requant work drops to quality-only.
B1 (IQ1_M slice) is now a fit lever only: no speed gain expected from the format itself.

## Revision 6 (2026-11-13 ~02:05Z): first speed numbers on 2× MI50 (all SMOKE, c1, 128 tokens, cold)
| Run | Placement (CPU-lane experts) | DSpark | Decode t/s |
|---|---|---|---|
| `…0146Z…smoke-c1` | 1,147 | off | 24.69 |
| `…0157Z…dspark-nodraft` | 2,094 (drafter on CUDA0) | loaded, never drafts | 20.88 |
| `…0151Z…smoke-c1-dspark` | 2,094 | on, acceptance 83–100 % | **38.22** |
- **DSpark is exact** (no-draft and DSpark runs are token-identical) and worth **+83 %** at equal placement (M).
- **Placement matters for both speed and tokens**: 947 more CPU-lane experts cost 15 % (24.69 → 20.88) and change the
  greedy stream at token 57 (CPU vs GPU expert numerics). Next placement lever: get the drafter's 8 GB off the MI50s
  (it pushes experts to the CPU), e.g. onto the 3070 (L6 territory) or a smaller drafter quant, and the PCIe lane.
- Combined target from here (I): DSpark + the 1,147-expert placement ≈ 24.69 × 1.83 ≈ **45 t/s** if the drafter can live
  elsewhere; that is inside the user's 40–50 t/s band.
- Source audit of T=1 vs T=N paths (Codex, `~/src/strata-dsv41-exact/EXACT-80346f.md`, reference only, not merged):
  sparse attention switches kernels at T ≥ 8; DSpark windows (block 5) stay below that.

## Revision 7 (2026-11-13 08:35 CET, Desktop session): new goal and gap list
- Owner closed Flash-Next (76.6 tok/s, other session). Latch TRIPPED (03:36Z, card 48 junction 90 C at 150 W, 65K prefill) read and cleared at 35 C idle; mclk reverted 1100 -> 1000 MHz; both caps set to 100 W (runtime) for the 64K runs. Pinned set (run/dsv41-pinned-80346f.sh) restarted 08:23 CET, run A in 64K prefill, junctions 58-62 C.
- Goal: DeepSeek-V4.1 default service + prefill and decode tok/s from a stable soak + quality vs reference.
- GAP (service): `strata-dsv41` only offers the stdin `--serve` protocol (dsv41_run.sh serve), no HTTP endpoint. A default systemd service needs an HTTP/OpenAI front-end (or the engine's own server mode, to be checked) before it can replace anything; no unit is installed yet.
- GAP (drafter placement): slim drafters exist (Q2_K 5.2 GB, IQ3_XXS 5.95 GB vs Q8_0 8.5 GB, dspark-src/); the dq2k smoke is queued after the pinned set. Acceptance + speed A/B pending.
- GAP (soak): prefill and decode tok/s must be measured separately over a multi-minute soak at 100 W vs 150 W; the 150 W/65K prefill already tripped the guard once.
