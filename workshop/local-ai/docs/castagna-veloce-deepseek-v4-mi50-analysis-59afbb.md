# Castagna Veloce: DeepSeek V4 Flash on two, three, and four MI50s

Status: REFERENCE — external measurements plus conditional arithmetic, NOT local engine/throughput validation.
Recorded: 2026-11-14, session 59afbb. User requested preservation of the setup, research, citations, and especially the three-card calculations. No GPU workload, hardware change, engine installation, or full model download was performed for this analysis.

## 1. Decision summary and evidence labels

- **External measurement:** four MI50 32 GB cards reportedly achieve 1,160.8 tokens/s pp2048, 63.5 tokens/s plain AR tg128, and 81.3 tokens/s DSpark serving [S2].
- **Exact header inspection:** the user's target GGUF contains 80.759428 GiB of tensor payload; the DSpark support contains 5.577792 GiB [S5–S6].
- **Three cards, conditional calculation:** 48.3 tokens/s plain AR in a calibrated weight-read model; 61.9 tokens/s only if DSpark rounds experience the same slowdown. These are scenarios, NOT measured speeds or confidence intervals. A compute-dominated prefill scenario gives 773.9 tokens/s, but three-card communication differs from the measured four-card path.
- **Two cards:** fully GPU-resident target/support weights do not fit. CPU-offload scenarios are materially slower; see section 7. No actual two-card Castagna throughput was measured.
- Do not use these conditional numbers as a guaranteed upgrade outcome, a physical ceiling, or a purchase justification. Local power, peer-access, placement, context, kernels and communication remain unmeasured for this engine.

## 2. The actual author's setup

The speed quotation is from **benpeterson40/castagna-veloce**, not antirez's DwarfStar engine. Antirez supplies the GGUF weights. Castagna Veloce is a llama.cpp fork tuned for MI50/gfx906 [S1–S3].

| Component | External test system [S2] |
|---|---|
| Installed GPUs | 8× AMD Instinct MI50 32 GB; this DeepSeek V4 benchmark uses **four**, one TP4 group |
| GPU VBIOS | 113-D1631700-111 |
| Interconnect | PCIe 4.0; three of eight slots x16, others x8; direct peer-memory paths when available |
| Host | AMD 64-thread server CPU, approximately 250 GB RAM; exact CPU SKU/motherboard not specified in cited table |
| OS | Ubuntu 26.04.1 LTS, Linux 7.0.0 |
| Software | Ubuntu ROCm/HIP 7.1, rocBLAS/hipBLAS 7.1, Clang 21.1.8 |
| Power/clocks | amdgpu defaults; performance level auto except card 0 high. No numerical watt cap stated in table |
| Benchmark date | 2026-10-05/06 |

Source snapshot inspected: Castagna commit **3483d462715d61f21ed5877836be35a724446359**. This is the code/documentation snapshot used for this analysis, not proof of the exact binary commit used in the author's October measurements.

### Exact weights supplied by the user

Repository revision **e7f04037032990db0346398d249baf9fb9df1ccc** [S5–S6]:

- Target: `DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf` — **86,720,111,488 bytes**, 80.764398 GiB file, 80.759428 GiB tensor payload.
- Drafter: `DeepSeek-V4-Flash-DSpark-support-0731.gguf` — **5,989,114,272 bytes**, 5.577792 GiB tensor payload.
- Checkpoint: **DeepSeek V4 Flash 0731**, NOT V4.1 Flash 1017 and NOT Qwen Flash-Next.
- Routed experts: IQ2_XXS gate/up and Q2_K down. Attention projections, shared experts and output Q8_0; other classes include F16/F32/I32 [S7 and direct headers].
- The author's remapping script converts the support GGUF to his DFlash/DSpark loader layout. Embeddings and output are shared with the target at runtime; additional runtime copies/workspace still require allocation checks [S8].

### Published serving recipe (external example, not a locally verified launch command)

```sh
HIP_VISIBLE_DEVICES=0,1,2,3 LLAMA_TP_GROUP=4 \
LLAMA_DSV4_OUTPUT_SPLIT=1 LLAMA_CKPT_LAST_VERIFY=1 GGML_CUDA_GCN_Q8_MVK=1 \
./build/bin/llama-server \
  -m models/deepseek-v4-gguf/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf \
  -ngl 999 -sm tensor -fa on -c 32768 -b 2048 -ub 2048 --jinja -np 1 \
  -md models/deepseek-v4-gguf/DeepSeek-V4-Flash-DSpark-dflash-0731.gguf \
  --spec-type draft-dspark --spec-draft-n-max 5 --spec-draft-ngl 999 \
  --host 0.0.0.0 --port 8080
```

Copied from [S3]. It binds all interfaces as published; local use should bind loopback unless network exposure is explicitly intended. It does NOT authorize stopping current services, taking a peer's GPUs, changing safety policy, or increasing caps.

Build flags published in [S1]: HIP enabled, gfx906 targets, Release, `GGML_HIP_NO_VMM=ON`, `GGML_HIP_GRAPHS=ON`, `GGML_CUDA_FA=ON`, `GGML_SCHED_MAX_COPIES=8`, `LLAMA_CURL=OFF`. No local build was attempted.

## 3. What the reported speeds measure

| Number | Author's method [S2–S3] |
|---|---|
| 1,160.8 pp | llama-bench, 2,048-token prompt; four/five runs, first discarded, remaining mean |
| 63.5 AR | llama-bench, 128 generation tokens, same benchmark methodology |
| 81.3 DSpark | llama-server, 20 varied prompts, 200 greedy tokens each; total output tokens / total decode time |
| DSpark acceptance | 43.1% of drafts accepted in that serving set |
| Context setting | Published server recipe reserves 32,768 tokens; does NOT demonstrate populated-32K throughput |

Code, lists and math are reported to draft better than stories/poems. A reserved context is not a populated context; these are not real-OMP agent-turn measurements. Comparing tg128 directly with the DSpark mixed-prompt set also changes workload, not merely speculation.

## 4. Local comparison and research provenance

Existing local evidence (no new runs):

- V4.1 Flash Coder on two MI50s: approximately 32–35 tokens/s in recorded benchmarks, including ~35 at 65K populated context; different checkpoint, pruning, quant and engine. See `../results/dsv41-speed-findings-80346f.md`, sections 1–5 and the 8122db continuation. This is NOT established real-OMP throughput.
- Qwen Flash-Next on two MI50s: 48.1 tokens/s on a real OMP turn with 2,578 input and 526 output tokens, run `20261114T2252Z-947360-flash262k-omp-realturn4`. See `../results/benchmarks.md`, “Real OMP turn at 262144”. Reserved 262K does not mean that turn populated 262K.
- Local cards use PCIe 3.0, with recorded x8/x16 host links, and a standing 150 W cap. Historical source evidence: `../STATUS.md` dated 2026-11-14 hardware observations and `../GOLDEN.md` G-SF-07. These are not fresh live checks in this documentation task.
- The author's faster server CPU, PCIe topology, peer access and unspecified numerical power settings cannot be assumed equivalent to ours.

Initial research inspected antirez/ds4's README, PERFORMANCE and Strix Halo guide [S9–S11]. They establish that DwarfStar uses these quants and has other-platform measurements, but they are **not the source of the 1,161 / 81.3 / 63.5 quotation**. The published baseline has M5 Max 39.35→27.64 t/s and DGX Spark 18.05→13.84 t/s from 2K→65K. Those are external, different-hardware results, not MI50 forecasts. A search hit for sudoingX's two-Spark V4.1 EXL3 project was an unrelated numerical match and was excluded.

Public discovery queries used in this conversation were `"" "DSpark" "81.3"` and `"deepseek" "1161" "63.5"`. The latter located Castagna's exact quotation. No private source/config/log context was sent in these searches. Other source retrieval used public URLs directly; no new external searches were needed to save this report.

## 5. Exact header inspection and partition arithmetic

Header inspection used HTTP Range reads, not full weight downloads: target initially 2 MiB (insufficient for its tokenizer), then 8 MiB; support 1 MiB. Target tensor table ends at byte 5,333,793 and contains 1,328 tensors. Support table ends at byte 5,421 and contains 81 tensors. These reads establish metadata/layout, NOT whole-file hash integrity.

Target metadata: hidden 4096, 43 blocks, 256 routed experts, six selected experts/token/layer, expert width 2048, 64 attention heads, eight attention output groups. The main GGUF advertises one nextn layer but lacks its `nextn.eh_proj` probe: the inspected loader resets that count to zero, using the 43 main blocks [S12].

| Role | Payload bytes | Modelled AR weight bytes/token |
|---|---:|---:|
| Routed experts | 77,913,391,104 | 1,826,095,104 = payload × 6/256 |
| Split attention projections | 4,951,375,872 | 4,951,375,872 |
| Split shared experts | 1,149,763,584 | 1,149,763,584 |
| Split output head | 562,626,560 | 562,626,560 |
| Other / predominantly replicated | 1,078,557,020 | 1,069,248,860 |
| CPU embedding | 1,059,061,760 | Full table excluded; actual row lookup is small |
| Total | 86,714,775,900 | 9,559,109,980 |

Quant sizes used: IQ2_XXS 66 bytes/256 values, Q2_K 84/256, Q8_0 34/32, F16 2/value, F32/I32 4/value. Routing ID tables are stored but not read in full each token. This is a **weight-read proxy**: it omits activation/quantization traffic, attention KV reads, cache behavior, actual kernel rates and communication.

The source rounds equal-share boundaries down to the tensor's required granularity [S4]:

| Dimension | Four-card split | Three-card split | Two-card split |
|---|---|---|---|
| Routed expert width, block 256 | 512/512/512/512 | 512/768/768 | 1024/1024 |
| Eight attention output groups | 2/2/2/2 | 2/3/3 | 4/4 |
| Shared width, granularity 64 | 512/512/512/512 | 640/704/704 | 1024/1024 |

Rotation balances layer allocations, not per-operation slowest-rank time. Three-way partitioning is not rejected simply because 64 heads is not divisible by three. Source accommodates uneven splits and generic non-power-of-two fallback reduction [S4, S13–S14]. This is source-level eligibility, NOT tested model execution.

## 6. Three-card calculation

### Capacity

Source-aware target weight residency, excluding the CPU embedding and rotating uneven shards across the 43 blocks, is approximately **27.11 / 27.34 / 27.34 GiB/card**. Rotation and tensor-class assumptions follow [S4]; these are allocation estimates, not allocator output. Average partitioned support adds approximately **1.95 GiB/card**. Runtime head copies, KV, allocator/workspace and staging must still fit. Reserving 32K does not fix their exact size without an actual engine allocation.

**Correction to the earlier conversation:** its 28.1–28.3 GiB/card target estimate counted the embedding on each GPU. The source keeps the input embedding on CPU [S4, lines 1708–1710]. The figures above supersede that estimate. Full target+drafter residency is plausible on three cards but unproven.

### Calibrated AR weight-read model

Let R, E, A, S, H be replicated, expert, attention, shared and head weight bytes/token from section 5. For N cards:

`C(N) = R + E*largest_expert_fraction + A*largest_attention_fraction + S*largest_shared_fraction + H*largest_head_fraction`.

This assumes comparable per-byte kernel costs and adds separate operators' slowest-rank costs. It is NOT aggregate HBM bandwidth or a complete performance model.

| Cards | Critical-card proxy GB/token | Relative to TP4 | AR if latency scales with proxy |
|---|---:|---:|---:|
| 4 | 3.191714140 | 1 | 63.5 t/s external calibration |
| 3 | 4.193576796 | 1.313894858 | **48.3296 t/s conditional** |
| 2 | 5.314179420 | 1.664992285 | 38.1383 t/s hypothetical resident case only |

TP4 time = 1000/63.5 = 15.7480 ms/token. TP3 = 15.7480 × 1.313894858 = 20.6913 ms/token. Hence 1000/20.6913 ≈ 48.3296 t/s. The calculator rounds vocabulary rows exactly; the earlier conversational calculation used H/3, changing the result by less than 0.0001 t/s.

### Sensitivity, not a confidence interval

If fraction f of the original latency stays unchanged and only the rest scales with the byte proxy, use `r = f + (1-f)*1.313894858`:

| Assumed unchanged fraction f | Conditional AR | DSpark only if its round latency scales by the same r |
|---|---:|---:|
| 0 | 48.3 | 61.9 |
| 0.25 | 51.4 | 65.8 |
| 0.50 | 54.9 | 70.3 |
| 0.75 | 58.9 | 75.4 |
| 1 | 63.5 | 81.3 |

No f was measured. Communication may change rather than remain fixed, so these rows are neither upper/lower bounds on real throughput nor a credible interval. The DSpark 61.8771 result is **81.3/1.313894858**, not an independently calibrated speculative model. Actual verification rows, accepted tokens/round and drafter latency are missing.

### Prefill and interconnect

Dominant expert/attention slowest-rank work rises 50%, giving the isolated compute-dominated scenario **1160.8/1.5 = 773.8667 pp**. This excludes replicated work and communication. The optimized 16-bit large-tensor collective explicitly dispatches only for four/eight ranks [S13, lines 2193–2200]; three ranks use another path. Small-tensor peer reduction can accommodate N-way communication, while absence of peer access falls back [S13–S14]. Our PCIe 3.0 topology cannot inherit the author's PCIe 4.0 timing. Consequently **no reliable three-card pp forecast is established**.

### Interpretation

The detailed calculation can produce a similar headline to the earlier naive 3/4 scaling by coincidence. It does not make 48.3 AR / 61.9 DSpark a verified forecast. The earlier 871 pp / 47.6 AR / 61.0 DSpark linear extrapolation is **superseded as a forecasting method**.

## 7. Two-card comparison, retained for completeness

Target weights require **40.388792 GiB/card** with TP2 replication and CPU embedding excluded. Support adds **2.859775 GiB/card** before any extra runtime head copies. Aggregate overflow is **16.777585 GiB target-only**, or **22.497134 GiB with support**, before KV/workspace.

With an **assumed** 2 GiB/card runtime reserve, offload whole layers' routed experts (not whole transformer layers):

| Configuration | CPU expert layers | CPU expert residency | GPU weight residency/card |
|---|---:|---:|---:|
| Plain | 13 | 21.9375 GiB | 29.4200 GiB |
| GPU support loaded | 16 | 27.0000 GiB | 29.7486 GiB |

Exact placement/load support still needs testing; the reserve is not a measured full-context requirement. Host RAM must also accommodate CPU embeddings, runtime, staging and the OS; mmap/page cache is not synonymous with all weights resident in RAM.

For 13 CPU expert layers, per output token:

- Parameters: `13*6*3*4096*2048 = 1,962,934,272`.
- Equivalent matmul work: **3.925868544 GFLOP**, excluding dequantization/routing.
- CPU expert bytes: **0.552075264 GB**.
- Remaining GPU byte-calibrated AR time: **24.858371 ms**.

| Independently assumed effective CPU rate | CPU compute time | No-overlap GPU+CPU AR scenario | CPU-only prefill ceiling at that rate |
|---|---:|---:|---:|
| 50 GFLOP/s | 78.52 ms | 9.67 t/s | 12.74 pp |
| 100 GFLOP/s | 39.26 ms | 15.60 t/s | 25.47 pp |
| 200 GFLOP/s | 19.63 ms | 22.48 t/s | 50.94 pp |
| 400 GFLOP/s | 9.81 ms | 28.84 t/s | 101.89 pp |

These CPU rates are NOT measurements. Prefill batches and decode GEMV need different effective-rate measurements; using one row for both is illustrative, not an assertion they perform equally. The arithmetic also checks an assumed 64 GB/s CPU weight-read floor; it does not establish achieved CPU bandwidth. Serial addition omits CPU/GPU overlap and additional overhead. **The conversational 10–22 t/s range is a subset of assumed scenarios, not a measured or confidence-bounded forecast.**

At 1160.8 pp, CPU experts alone would require **4.557148 TFLOP/s effective processing** in this placement. The author's pp is not a credible expectation from this CPU-offload scenario.

With 16 CPU expert layers and support resident, target verification costs **4.831838208 GFLOP per verified row**. DSpark verifies multiple rows and commits variable outputs; multiplying AR by 81.3/63.5 is invalid. No defensible two-card DSpark throughput was established.

Offloading entire early transformer layers is worse for CPU weight traffic: a 12-layer example reads **2.472705056 GB/token** on CPU, versus 0.552 GB for the 13-layer expert-only example. Streaming weights from RAM instead is a different engine/placement hypothesis with PCIe costs; no validated implementation or speed result is claimed.

## 8. Reproduction, limitations, and next action

Standalone stdlib-only calculator: [`castagna-veloce-deepseek-v4-calculations-59afbb.py`](castagna-veloce-deepseek-v4-calculations-59afbb.py).

```sh
python3 docs/castagna-veloce-deepseek-v4-calculations-59afbb.py
```

It checks the saved header totals, split arithmetic, memory scenarios and conditional latency formulae. Passing arithmetic does not validate execution, numerical correctness, safe allocation, peer access or speed. No source/weight SHA256 verification, local build, populated-context test or GPU benchmark was performed.

Next useful work, only in an explicitly coordinated GPU window: verify build compatibility; inspect actual two/three-card allocations, peer links and per-card workspace/KV; measure CPU expert kernels; check correctness; benchmark matched populated context and realistic OMP turns under existing safety/cap policy. No new hardware purchase, firmware change, cap raise, service interruption or model download is implied.

Documentation verification checkpoint: saved calculator passed after correcting a copied support-payload assertion (the role constants were correct); report/index readback checks follow. Project session checks ran: runs/research-log/docs-context/docs-audit passed; golden checks failed on existing hardware/fan identity and table-structure inconsistencies outside this documentation scope. No owned GPU jobs exist.

## 9. Sources

Pinned Castagna source base for S1–S4, S8, S12–S14: `3483d462715d61f21ed5877836be35a724446359`.

- **S1:** [Castagna README: models, build, kernels, hardware](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/README.md).
- **S2:** [Author's test system and benchmark protocol/results](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/docs/BENCHMARKS.md).
- **S3:** [DeepSeek V4 Flash model guide, exact files and launch recipe](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/docs/models/deepseek-v4-flash.md).
- **S4:** [Tensor classification, split granularity, rotation and CPU input placement](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/src/llama-model.cpp#L379-L995); embedding CPU placement at lines 1708–1710.
- **S5:** [User's exact target GGUF](https://huggingface.co/antirez/deepseek-v4-gguf/blob/e7f04037032990db0346398d249baf9fb9df1ccc/DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-chat-v2-imatrix-0731.gguf). Direct header inspection in this session supplies the exact tensor totals above.
- **S6:** [Matching DSpark support GGUF](https://huggingface.co/antirez/deepseek-v4-gguf/blob/e7f04037032990db0346398d249baf9fb9df1ccc/DeepSeek-V4-Flash-DSpark-support-0731.gguf). Direct header inspection supplies support totals.
- **S7:** [Antirez quantization recipe/model card at the user's revision](https://huggingface.co/antirez/deepseek-v4-gguf/blob/e7f04037032990db0346398d249baf9fb9df1ccc/README.md).
- **S8:** [DSpark remapping and shared embedding/head note](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/tools/mi50/dspark_remap.py).
- **S9:** [DwarfStar README, consulted as background, not benchmark provenance](https://github.com/antirez/ds4/blob/main/README.md).
- **S10:** [DwarfStar performance baseline, different hardware](https://github.com/antirez/ds4/blob/main/docs/PERFORMANCE.md).
- **S11:** [DwarfStar Strix Halo backend requirements](https://github.com/antirez/ds4/blob/main/docs/STRIX_HALO.md).
- **S12:** [DeepSeek V4 loader, nextn probe and tensor shapes](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/src/models/deepseek4.cpp#L21-L185).
- **S13:** [N-way peer collective eligibility and four/eight-only 16-bit dispatch](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/ggml/src/ggml-cuda/ggml-cuda.cu#L2104-L2272).
- **S14:** [Generic reduction including non-power-of-two fold/copy-back](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/ggml/src/ggml-backend-meta.cpp#L2795-L2850); group creation in [llama.cpp](https://github.com/benpeterson40/castagna-veloce/blob/3483d462715d61f21ed5877836be35a724446359/src/llama.cpp#L157-L185).

Background DwarfStar main-branch links are mutable and were read on 2026-11-14; none contributes to the MI50 arithmetic. Public benchmark claims were read from the author's documentation, not independently reproduced or validated against raw logs.

## 10. Documentation verification

- Standalone calculator executed successfully: `CALCULATIONS_PASS: arithmetic only; allocations and throughput NOT runtime-verified`. It exercises all saved arithmetic scenarios and assertion checks. Initial execution caught a mistyped expected support-total constant, which was corrected from the previously parsed tensor totals and rechecked.
- `python3 scripts/check_all.py --session 59afbb` executed. Runs, research-log, docs-context and docs-audit passed. Overall check FAILED on the existing golden layer: changed RTX PCI identity, inactive legacy fan owner, other stale live rows and G-SF-18 table cell count. These unrelated files/checks were not weakened or repaired.
- Final report/calculator/index readback check must print `CASTAGNA_DOCS_AND_CALCULATIONS_PASS`. This validates saved documentation and reproducible arithmetic, not any local inference-speed claim.
