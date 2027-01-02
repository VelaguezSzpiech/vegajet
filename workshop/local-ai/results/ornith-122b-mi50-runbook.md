# Ornith-1.5-122B on 1× MI50 32 GB + RTX 3070 8 GB + 62 GiB DDR4-3000 — fastest possible

> **SUPERSEDED figures (2026-11-09):** this runbook's **89.5 GB/s** RAM figure is wrong for this box
> (measured 63–72 GB/s, `FINDINGS.md:47`) and its **45–50 t/s** expectation did not hold: the measured
> result is **17.59 t/s** at `--n-cpu-moe 22`. The Strata q36 route is built but **has no speed row until the
> gate passes**. Kept for the historical reasoning, not as numbers to use.

Sweep 15 (Q302–Q335). **Nothing here has been run on this box yet.** Every speed carries its provenance:
*measured-ours* means we took it, *reported* means someone else's rig with hardware named, *DERIVED* is our own
arithmetic over logged facts. Baseline to beat: **Flash-Next 26 t/s decode / 213 t/s prefill** (Q2_0, ncmoe 10, ours).

---

## 1. Verdict

| Configuration | Expected decode | Expected prefill | Effort | Risk |
|---|---|---|---|---|
| **A. llama.cpp, MI50 only**, `UD-IQ3_XXS`, `--n-cpu-moe 24`, MTP on | **≈45–50 t/s** [DERIVED, matches a 5090's measured 47.6] | ~600 t/s on a gen5 card → **~200 t/s** on our PCIe 3.0 [DERIVED] | one download + a sweep | low |
| **B. llama.cpp, MI50 + 3070**, experts split across both + `--moe-cache-mib` | +? — the 3070 removes PCIe-shipped bytes | **+50–65 %** [DERIVED from an iGPU-as-helper measurement] | cross-vendor build | **medium-high**: silent-corruption class bugs reported |
| **C. Abyss**, single card + CPU lane | **41–43 t/s** base, **50–59 with NextN** [reported, 32 GB card] | **359 t/s** @575 tok, **1,348 t/s** @8K [reported] | pack + config | **no gfx906 path documented; no layer split, so the 3070 is unusable** |

**Do A first.** It is the only configuration where every number transfers to us by arithmetic rather than
analogy, it needs no fork, and it is reversible. Then measure B's correctness before trusting B's speed.

The headline arithmetic that makes A plausible on a 1024 GB/s card: **decode here is bound by DDR, not HBM.**
At 3.06 bpw the model reads ~3.8 GB/token; with half the experts in RAM that is ~1.9 GB against our **89.5 GB/s**
triad → **~21 ms → ≈47 t/s**. A 5090 with 1,792 GB/s measured **47.6** on the same file and the same offload shape
because it hit the same DDR wall. Our Threadripper's DDR4-3000 is *equal* to that rig's DDR5-7400 (89.9 GB/s
measured on their `membw.c`).

---

## 2. What we are running

| Property | Value | Source |
|---|---|---|
| Arch / params | `qwen35moe`, 124.6 B total, **10 B active**, 256 experts × 8 routed | GGUF header, reported |
| Layers | 48 = 12×(3 Gated DeltaNet + 1 full attention); **only 12 layers grow a KV cache** | reported |
| KV | 24 KB/position FP16 → **1.6 GB at 64K, 6.4 GB at 262K** | reported |
| File | `unsloth/Ornith-1.5-122B-GGUF`, **`UD-IQ3_XXS` = 49,515,667,712 B = 46.10 GiB = 3.06 bpw**, sha256 `027a9a48` | reported |
| Inside it | **experts 41.2 GiB**, everything else 4.9 GiB (incl. the **NextN/MTP block, 2.39 GiB**) | reported |
| Licence | MIT | — |

Our build already runs it: `~/src/llama.cpp` @ `80088fa` (b12171) registers `{ LLM_ARCH_QWEN35MOE, "qwen35moe" }`
and ships both the DeltaNet path and the complete `LLM_TENSOR_NEXTN_*` set. *Measured-ours: source inspection.*

---

## 3. The two-phase physics (this decides every flag)

| | Prefill | Decode |
|---|---|---|
| Bottleneck | **PCIe**, because CPU-hosted experts are *copied* to the GPU | **DDR bandwidth**, because the experts are *computed on the CPU* |
| Why | `GGML_OP_OFFLOAD_MIN_BATCH` default **32**: a `MUL_MAT_ID` with ≥32 tokens offloads to GPU | at 1 token it is below the threshold, so experts run on CPU |
| Lever | `-ub`, fewer offloaded layers, a second GPU, expert cache | fewer bytes/token, more experts in VRAM, MTP drafts |

**Our link: PCIe 3.0 x16 ≈ 15.75 GB/s — numerically the same as the Gen4 x8 link in the reference measurement.**

Two consequences:

- `pp_max ≈ batch_tokens × link_bw / offloaded_weight_bytes`. At n-cpu-moe 24 (~22 GB offloaded):
  `512 × 15.75 / 22 ≈ 365 t/s` ceiling → **~200 t/s at the 55 % utilisation two independent rigs measured** (Q321).
  Where their gen5 card got 628 t/s, we get a third. **Prefill is what we lose, not decode.**
- **`GGML_OP_OFFLOAD_MIN_BATCH` explains why our Flash-Next prefill is already ~213 t/s** and why raising `-ub` is
  worth more to us than to them.

---

## 4. Configuration A — single MI50, llama.cpp (do this first)

```bash
# 1. file (one 49.5 GB single-file quant, resumable)
M=~/LocalAI-models/ornith122b/Ornith-1.5-122B-UD-IQ3_XXS.gguf

# 2. first light: does it load and how fast, without any tuning
~/src/llama.cpp/build/bin/llama-server -m "$M" \
  -ngl 99 --n-cpu-moe 38 -c 16384 -fa on -t 16 -tb 16 \
  --jinja -np 1 --host 127.0.0.1 --port 8080

# 3. the sweep that matters (watch VRAM between steps, lower N until ~1 GB free)
for n in 34 32 30 28 26 24 22; do
  ~/src/llama.cpp/build/bin/llama-server -m "$M" -ngl 99 --n-cpu-moe $n \
    -c 16384 -fa on -t 16 -ub 2048 -b 4096 --jinja -np 1 --port 8080 &
  # measure, then kill
done

# 4. MTP on top (needs the embedded NextN block, already in this GGUF)
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.6
```

**Why each flag** (all from the reference sweeps):

| Flag | Value | Evidence |
|---|---|---|
| `--n-cpu-moe` | start 38, walk down to 22 | 38 is the published starting point *for the 122B on a 32 GB card* (Q320); the 5090 sweep went 34→20, gaining 2–4 t/s per step (Q305) |
| `-ub` / `-b` | **2048 / 4096** | `-ub 2048` vs `512` = **+59 % prefill** (Q325); `-b 4096 -ub 2048` recommended for prompt-heavy single-user MoE (Q332) |
| `-t` | explicit, 16 | omitting it let llama.cpp pick 128 threads → **2.5 t/s** vs 15.9 with `-t 32` (Q306) |
| `-fa on` | on | standard, and gfx906 has MMQ/dp4a paths only under HIP (Q315) |
| `--moe-cache-mib N` | after the sweep | **present in our llama-server**, absent from llama-bench; "GPU cache size in MiB for the MoE experts kept in the CPU, split among GPUs like `--tensor-split`" (Q314/Q325). Published class of gain: **+84 %** (Q311) |
| `--spec-type draft-mtp` | n-max **2** | MI50 sweep: 1→68.2, **2→70.2**, 3→67.9, 6→59.0 t/s (Q315); confidence gate `--spec-draft-p-min` turned a measured *slowdown* into a win on creative text (Q320) |
| `--no-mmap` | try both | copies weights into RAM instead of mapping: leaving mmap on cost **82 % of prompt-reading speed** on a 397B (Q320) — but we have only ~12 GB spare after 49.5 GB, so verify it does not thrash |

**Do not** use `--cpu-moe` (all experts to CPU): 5.3 t/s vs 75.9 t/s for a surgical split, same card and quant (Q307).
**Do not** pass two `-ot` flags: silently sends everything to the last target (Q307).

---

## 5. Configuration B — adding the 3070

Three separate mechanisms exist; they are not equivalent.

1. **llama.cpp expert split.** `-ot 'blk\.(...)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CUDA0'` moves chosen expert
   blocks to the 3070. Measured elsewhere: **tg 38.20 with a second GPU vs 35.20 with CPU**, i.e. only +8.5 %, with
   the author concluding the PCIe/scheduling overhead made the idea marginal (Q308).
2. **Cross-vendor single process.** `daimonionnn/multi-gpu-llm-toolkit` runs ROCm/HIP *and* CUDA in one
   `llama-server`; its `rocm-cuda` combo is "usually fastest; most driver-sensitive". It also reports **silent output
   corruption when splitting across two ROCm devices** and a **~35 % decode loss** class of multi-GPU bugs elsewhere
   (Q319/Q332). **Any B configuration must pass a token-identity check, not just a timing check.**
3. **Strata/Abyss expert tiers.** `--expert-cache-device1 N|auto` fills helpers; "[quote removed]",
   "helpers serve decode only", no P2P needed, **measured on HIP: 40 → 66 t/s (+65 %)** on 2× RX 6900 XT with
   PCIe 4.0 x8 — but the tier is **CUDA-helper-only** in the shipped code, and Abyss explicitly lists
   **"a layer split" as not yet implemented** (Q333/Q329).

**Why it is still worth trying:** the mechanism that produced the largest measured second-GPU win was *not* a layer
split — it was **in-place computation**. A second device holding the 18 overflow expert layers gave **+66 % prefill
and +58 % generation over system RAM with the same physical memory**, because the bytes stopped crossing the link
(Q321). A 3070 is a far better host (448 GB/s HBM) than the iGPU that produced that number (shared LPDDR5X).

**Rank order for B:** correctness probe first (same prompt, greedy, compare tokens with A) → then
`--moe-cache-mib` → then `-ot` to CUDA0 → only then cross-vendor builds.

---

## 6. Configuration C — Abyss (fastest single-card engine, no 3070)

Strata-derived, documents `qwen35moe` explicitly, and the only engine here with **per-layer validation against
llama.cpp** (`GLM_CB_DIR`).

- Sizing for a 32 GB card: **dense 5.4 GB on the GPU + ~25 GB of experts (98 of 256 per layer)**, RAM tier ~60 GB so
  decode reads nothing from the SSD (Q329).
- Reported on a 32 GB R9700 + iGPU lane + 94 GB RAM: **41–43 t/s** decode; **57** with n-gram drafts; **76** with
  three drafts; **59 on code / 50 on prose with the NextN block** (92 % drafts accepted). 8K prompt **1,348 t/s**.
- Our box lacks the "lane" device (it is an AMD iGPU role), so we would land near their **CPU-lane** rows: 33 t/s
  base, 42 code / 39 prose with NextN.
- **Blockers:** no documented gfx906 path (docs are RDNA/Strix Halo), **no layer split**, and multi-GPU is NVIDIA-only.
- **One repack is mandatory either way:** unsloth's NextN block keeps Q8_0 experts that Abyss's decode kernels refuse
  → `tools/nextn_pack.py --out …-nextn-q4k.gguf` (1.5 GB, ~2 min) and `STRATA_GLM_MTP_GGUF`.

---

## 7. Lever register — every measured gain, ranked

| Lever | Gain | Where measured | Status for us |
|---|---|---|---|
| HIP instead of Vulkan | **8.7×** decode (9.4→82 t/s) | MI50 32 GB | already HIP |
| MTP + confidence gate | 22.3→16.9 ms/token (59 t/s, 92 % accept) | 32 GB R9700 | **untried** — highest value |
| `--moe-cache-mib` expert cache | +84 % class | upstream PR #29887, 30B T4 | **untried**, flag present |
| `-ub 2048` vs 512 | **+59 % prefill** | 2×R9700 gen5 | **untried**, one flag |
| Explicit `-t` | 2.5 → 15.9 t/s | EPYC container | **untried**, one flag |
| Second GPU for experts | +66 % pp / +58 % tg | iGPU vs RAM | **untried**, cross-vendor risk |
| `--pipeline-windows 2` | **+36 %** decode | 2× MI50 16 GB, Strata | Strata-only (Flash-Next) |
| gfx906 rocBLAS solution table | **+9.6 %** prefill | MI50 32 GB, Strata | Strata-only |
| `STRATA_ROUTE_TAIL_SKIP=7` | +8.5 % | gfx1100, Strata | needs low hit rate to matter |
| `--remote-expert-opt` | +63 % mixed / **+132 % code** decode | dual 4090, Strata helper | CUDA-primary only |
| `--adapt-async` | +6.2 % | gfx1100, Strata | Strata-only |
| MTP n-max 6→2 | **+19 %** | MI50, 35B-A3B | **untried** |
| HIP-graphs build | +12 % gen | MI50 | build flag, Llama.cpp |

## 8. Traps — measured negatives that will waste an evening each

- **MTP can lose.** 144 drafted / 30 accepted → 10.9 t/s in a task run (Q306). Break-even acceptance ≈ **41–42 %**;
  at 29 % accept it is −15 % (Q315). Always report acceptance next to speed.
- **`--cpu-moe`** = 5.3 t/s vs 75.9 for a surgical split (Q307).
- **Two `-ot` flags** silently collapse to the last one (Q307).
- **f16 KV cache is 2.5× slower** on gfx906 (no tensor cores) (Q315).
- **Do not split across two ROCm devices** without a token check — silent corruption (Q319).
- **Vulkan layer split** on some cards loses ~35 % decode and degrades over repetitions (Q332).
- **Auto-fit overrides manual placement** — disable with `-fit off` before tuning (Q322).
- **Strata 0.1.45 on gfx906 is ~13 % slower at 32K than 0.1.43.1 and answers differently** (Q328). Pin versions.
- **`STRATA_SPLIT_OWN=1` costs decode**; `STRATA_PREFILL_HELP=1` does nothing (Q328).
- **Tail-skip does nothing at ~100 % VRAM hit** — only matters when the hit rate drops, i.e. our case (Q330).
- Our **100 W cap** is below the 225 W of every MI50 measurement quoted here. It is a thermal choice with a
  throughput price, not a hardware limit (Q330).

---

## 9. Measurement protocol (so the numbers are ours)

1. `llama-bench` **cannot** measure `--moe-cache-mib` or MTP acceptance → use `llama-server` and time `/completion`,
   which is also the only way to read acceptance (Q306/Q315).
2. Report per-cell: `--n-cpu-moe`, `-ub`, n-max, acceptance %, VRAM peak, junction temp, and **context depth**
   (`-d 0,8192,32768`) — the reference showed decode holds 96 % to 32K, so a single shallow number is misleading.
3. Warm up and discard one run; A–B–A ordering for any A/B.
4. Compare every cross-GPU or cache configuration on **token identity**, not just tok/s.
5. Acceptance gate: **≥22 t/s real coding**, parity on the existing 20-task set, zero silent truncation.

## 10. Open, unverified, worth one query each

- Does the **sakuumomo/Strata `pr/engine-hybrid-cuda-hip`** branch let a HIP primary drive a CUDA helper (our exact
  pairing)? If yes it is the highest-value path in this document.
- Does **`--moe-cache-mib`** help at our split (56 % of experts VRAM-resident), or is the cache redundant once so
  many experts are resident?
- Does **`GGML_OP_OFFLOAD_MIN_BATCH`** tuned upward reduce our per-token uploads at batch 1, or is the threshold
  already right for gfx906?
- Is the **`xxdoman/llama-mi50-rocm7.2` v5** image (b11857 + expert cache + MTP, gfx906, prebuilt) usable as-is on
  our ROCm? That would remove the build step entirely.

---

*Sources: every claim traces to `results/research-log-mi50.md` Q302–Q335. Companion:
`results/sweep14-model-landscape.md` (why this model), `results/deepseek-v41-flash-mi50-report.md` (the other
candidate).*
