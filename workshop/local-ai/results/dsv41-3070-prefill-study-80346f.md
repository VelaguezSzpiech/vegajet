# RTX 3070 prefill study — 80346f — 2026-11-13
Report written by a Codex agent (gpt-6.1-sol, medium); moved here by session 80346f.
Status: source/log investigation; transfer bounds, no successful GPU measurement. No MI50 execution, lock acquisition, or service changes.

## Evidence and limits
Paths below: `E=$HOME/src/strata-dsv41-gfx906`, `R=$HOME/local-ai/results/runs`, `P=$MNT/coding/models/dsv41-flash-1017-coder/IQ2_XXS/maya-ds4`.
Source citations refer to the inspected working tree, not a clean-commit assumption.
`P/ds4.txt:2-14`: D=5120, 40 target layers, 192 experts/layer, 6 picks/token, FF=2304, hyperconnection multiplier H=4.
`P/tensors.txt:29,221,415,609`: the pack mixes types: layer-0 routed down is IQ1_M; shared matrices are Q5_K, 8,110,080 bytes each. Pack name does not imply every tensor is IQ2_XXS.

Measured logs (65008 actual prompt tokens, not a reserved 65536-token context):
- `R/20261113T0723Z-80346f-dsv41-bench-c64k-n256-pin-on-a-r1/output.log:10-11`: 438.696 s, 148.18 tok/s.
- `R/20261113T0732Z-80346f-dsv41-bench-c64k-n256-pin-on-b-r1/output.log:10-11,16-17`: 444.377 s, 146.29 tok/s; decode 29.43 tok/s.
- `R/20261113T0741Z-80346f-dsv41-bench-c64k-n256-pin-nodraft-r1/output.log:11`: 444.142 s, 146.37 tok/s.
- Earlier `0219Z...off-r{1,2,3}/output.log:11`: 163.48/163.19/162.88 tok/s; `0301Z...dspark-r{1,2,3}:11`: 163.92/175.55/175.62. These are different placement/cache/operating conditions, not an RTX A/B.
Use 148 tok/s (6.7568 ms/token) as the owner's reference for arithmetic below; no candidate acceleration has been measured.

## Where prefill goes
**Code evidence:** chunked prompt differs fundamentally from decode.
- `E/src/dsv41/ds4_model.cu:12080-12146`: sparse attention, output projections, hyperconnection postprocessing, routing/sort, then three shared-expert GEMMs on the device.
- `:12147-12162`: host pumps expert copies while waiting, then stream synchronization and host bounds inspection. Many launches and synchronization exist, but their wall-time fraction is unknown.
- `:12242-12310`: flow/streamed expert batches and resident experts both execute GPU kernels; events overlap copies and compute. `:12313-12327` maps nonresident experts into the streaming plan.
- Thus “2073 CPU-lane experts, 17.7 GB, 12 threads” (`0732Z.../output.log:3-9`) describes residency/decode placement, NOT proof that those experts execute on the CPU during long prefill.
- `:12330-12346`: pipeline boundaries copy hidden state plus pre/topk/candidate arrays through host buffers. `:12349-12353` pipelines chunks between device groups.
- Engram I/O also occurs: `0732Z.../output.log:12` reports 1,027,974 read rows, with 67.1% avoiding reads. No prompt I/O elapsed-time breakdown is logged.
**Evidence gap:** none of these c64k output logs contains the `ds4 prompt GPU time`/`ds4 prof` table. GPU layers vs CPU work vs launch gaps vs DMA cannot be assigned measured percentages.
`ds4_main.cpp:2807-2817` prints decode timing; its CPU 9.51 ms/token is not prefill evidence, nor additive to all other overlapping timers.
`ds4_model.cu:1741-1777,13547-13576` already provides `DS4_PROF=1` prompt stages, expert kernel events and streamed waits; summed device times are not critical-path wall time.
**Inference:** expert weight streaming and quantized GEMMs are plausible targets; blaming the 12-thread CPU lane or host launches alone is unsupported.

## PCIe evidence and bounds
`lspci -vv -s {09,45,48}:00.0` was attempted: capabilities are `<access denied>`, so LnkSta is unavailable unprivileged. No privilege escalation attempted.
Read-only sysfs fallback captured in `/tmp/dsv41-3070-study/evidence.txt`:
| Card / path | Observed link | Limiting upstream link |
|---|---|---|
| RTX 3070 <pci-09>, root 00:01.3 | 2.5 GT/s x8 (idle observation) | same 2.5 GT/s x8 |
| MI50 <pci-45> via 43/44 | 16 GT/s x16 internal | 40:01.3 and <pci-43>: 8 GT/s x8 |
| MI50 <pci-48> via 46/47 | 16 GT/s x16 internal | 40:03.1 and <pci-46>: 8 GT/s x16 |
Endpoint Gen4 does not make the MI50 host path Gen4. RTX load-state negotiation is unmeasured.
Encoding-only ceilings: Gen1 x8=2.000 GB/s; Gen3 x8=7.877 GB/s; Gen3 x16=15.754 GB/s. Payload throughput is lower.
Gen3 RTX x8 below is an explicitly conditional scenario, not a verified active link.
Mixed AMD/NVIDIA transfers are conservatively host-staged; no peer DMA capability is assumed.

## Transfer arithmetic per chunk
T=8192 from logs line 3. FP32 normalized branch input/output B=T*D*4=167,772,160 bytes=160 MiB; full hyperconnection state H*B=640 MiB.
At T=512, B=10 MiB; costs scale linearly, plus fixed launch/IPC latency. Branch cuts must preserve normalization, routing and summation semantics.
| Design | Crossings and bytes per chunk | Transfer lower bound, RTX Gen3 x8 / observed Gen1 x8 |
|---|---|---|
| A: selected nonresident expert bank, once/layer | input B and reduced output B; four PCIe legs: AMD→host→RTX→host→AMD =4B=640 MiB/layer | RTX legs 42.60/167.77 ms; AMD x8 legs ≥42.60 ms (x16 ≥21.30) |
| B: shared expert branch | same 4B/layer; all 40 layers=25 GiB aggregate legs/chunk | same per layer; total serial ≥3.408/8.415 s if AMD x8 throughout |
| C: attention+dense branch | same 4B/layer if mHC pre/post remain AMD; additional state migration at decode handover | same activation floor; depends on persistent KV/cache and scratch |
| D: contiguous complete layers | two boundaries, 4*H*B=2.5 GiB/chunk, plus pre/topk/candidate state | serial ≥340.8/841.5 ms using AMD x8 for both boundaries |
A can transfer only participating token rows: replace T by U unique selected rows and locally reduce all expert contributions; sending six expanded expert rows instead can multiply traffic up to sixfold.
B/C's 40-layer serial floors are 0.416/1.027 ms/token. Overlap may hide some cost; contention, staging and IPC can increase it.
D's floor is 0.0416/0.1027 ms/token, excluding extra boundary arrays from `chunk_xfer` and KV handover.
For A, bank weights W add host→RTX W at initialization; streaming replacements each chunk adds W_chunk / RTX bandwidth. They must be counted separately from activations.

## Feasibility, predictions and ranking
No honest point forecast is possible without stage timings and CUDA kernel rates. Conditional predictions below expose the missing variable rather than invent it.
For any design, predicted rate=1000/(6.7568 - S + C), where S is **critical-path** ms/token removed and C includes CUDA compute, copies and IPC. Pipeline imbalance can reduce S.
1. **A — fixed hot subset of nonresident experts:** best upside/capacity fit; retain decode placement. All 17.7 GB cannot fit 8 GB. A 4 GiB resident bank is a proposed budget, not a measured allocation; layer-0 expert triplet is 7,741,440 bytes (tensor table), other layers/types must be counted individually. Keep staging/scratch/display headroom; do not preallocate the whole card.
   If all 40 layers participate densely, copying alone costs ≥0.416 ms/token in the conditional Gen3 case. If S minus CUDA/IPC time is 1 ms/token, rate ≤157.7 tok/s; if zero, ≤139.4. These are sensitivity cases, not expected measured gains. Medium/large implementation: selected-bank routing, grouped quant kernels, reduction, fallback and parity tests.
   Decode risk: low if strictly prefill-only and original weights stay resident on MI50/CPU; contention or changed rounding can alter results. This replaces streamed MI50 work, not necessarily CPU math.
2. **B — shared experts:** cleanest branch experiment; fixed weights and three GEMMs. Target layer-0 shared triplet=24,330,240 bytes (`tensors.txt:221,415,609`); all target layers must be summed, but shared weights alone are small relative to 8 GB (129 entries including drafter sum to 1,086,013,440 bytes).
   Same sensitivity rates as A with dense 40-layer traffic; must save >0.416 ms/token plus CUDA compute/IPC at Gen3, >1.027 at observed Gen1, to win. Small/medium implementation for one-layer prototype; medium for scheduling all layers. Decode risk low with prefill-only dispatch; summation parity must be tested.
3. **D — a few complete layers:** least recurring activation traffic, but routed weights+KV+workspace restrict layer count. Layer-0 expert triplets alone are 192*7,741,440=1.486 GB; do not extrapolate that quant to all layers. With net S after CUDA compute=1 ms/token, boundary-only scenario gives ≤172.5 tok/s (Gen3) or ≤170.9 (Gen1).
   Large implementation and decode risk: KV/compressor/index/Engram state ownership and exact migration back; pipeline bottleneck may simply move. Not a cheap prefill/decode switch.
4. **C — attention/dense across many layers:** CUDA may speed GEMMs, but cache, indexer, compressed attention and scratch share 8 GB. Full attention intermediates are much larger than B (see `ds4.txt:4-10`); token slabs required. Same branch traffic floor as B; no defensible speed claim without stage profile. Very large implementation, high handover/correctness risk.
5. **Generic llama.cpp RPC or whole-model prefill server:** not a plug-in backend here. No RPC integration found in `src/dsv41`; custom pack, mHC and sparse/compressed state require explicit marshaling/conversion. Same branch/boundary bytes still apply, plus RPC serialization; no throughput estimate beyond the formula. Largest scope and state-compatibility risk; reject as first experiment.
Mixed runtimes in one process require a separately compiled CUDA module behind a C ABI with host buffers; HIP-mapped source names are not independent CUDA device handles (`E/CMakeLists.txt:3087-3121`). A separate CUDA worker avoids symbol/runtime coupling but adds IPC; neither design has been validated here.

## Measurement attempt and cheapest decisive experiment
Existing CUDA llama.cpp library found at `$HOME/src/llama.cpp/build/bin/libggml-cuda.so`; `$HOME/src/llama-build` is HIP-only (`CMakeCache.txt`, GGML_CUDA=OFF). No rebuild attempted.
Scratch CUDA copy probe: `/tmp/dsv41-3070-study/copy.cu`; sizes 10/80/160/640 MiB, pinned host buffer, synchronous H2D/D2H, 12 repeats, 640 MiB VRAM cap, 90-second timeout.
It compiled, but `cudaSetDevice(0)` failed: “no CUDA-capable device is detected”; this session exposes no `/dev/nvidia*`. No CUDA allocation or timing occurred. Therefore all transfer rates above are ceilings/estimates, not benchmark results. No expert-rate comparison was feasible.
**Single cheapest engine experiment:** one shared-expert branch on one representative layer/chunk, in a copy/worktree, switched between original HIP and a CUDA worker holding just that layer's Q5_K triplet. Use real normalized input, actual host staging in both directions, timed CUDA compute, and numerical output comparison; T=512 then 8192, under the owner's later lock window.
Record paired layer wall times including launch/IPC and exact bytes; keep all decode dispatch unchanged. Also enable existing DS4_PROF to establish that layer's representativeness (do not use DS4_PROF_SYNC: source :13463 warns prompt events can hang that path).
If HIP branch time ≤ CUDA compute+roundtrip+IPC, that branch loses immediately; if faster, multiply measured savings by profiled eligible calls, account for pipeline overlap, then run matched 65K A/B prefill and decode parity. This proves/kills B cheaply and measures the activation-transfer tax shared by A/C; it does not alone kill expert-bank acceleration.
**Verdict:** PCIe activation volume alone does not rule out a 3070 tier, but no measured gain is established. Prioritize A for potential payoff, B for the cheapest proof, then D, C, RPC. Do not implement broad mixed-backend attention before measuring B and the actual prompt profile.

## Addendum (session 80346f, 09:12 CET): measured 3070 copy throughput
The agent's probe (/tmp/dsv41-3070-study/copy) run on the host, pinned buffers, 12 repeats, while the MI50 soak was running:
10 / 80 / 160 / 640 MiB: H2D 6.63-6.66 GB/s, D2H 6.55-6.64 GB/s (160 MiB = 25.2 ms each way). So the 3070 link runs at Gen3 x8 under load (the 2.5 GT/s reading was idle power saving).
Consequence for designs A/B/C (per 8192-token chunk, 160 MiB in + 160 MiB out per layer on the 3070 side, same again on the MI50 side): ~50 ms/layer on the 3070 legs plus >= 21-43 ms on the MI50 legs = roughly 3-4 s for 40 layers per chunk, against ~55 s per chunk today (148 tok/s): a 5-7% tax before any compute. An offload has to remove more than that from the critical path. Next step: a DS4_PROF=1 prompt run to see whether shared experts / streamed experts are a large enough share.
