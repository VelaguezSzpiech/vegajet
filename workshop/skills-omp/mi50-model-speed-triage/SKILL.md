---
name: mi50-model-speed-triage
description: "Decide which open-weight model can hit a target tokens/sec on the gfx906 MI50 box, and verify it will load, before downloading anything"
---

# MI50 model speed triage

Use when asked "[quote removed]", "[quote removed]", or before recommending a download.

## 1. Classify the model shape

From the model card, get total params, active params, and the best quant size for this box.

- **Dense** — bandwidth-bound, but the achieved GB/s is a kernel property. Measured ladder on this silicon:
  pure contiguous read **849.5 GB/s** (83 % of 1 024), fused expert streaming **743.6 GB/s**, best
  end-to-end dense decode (tuned `MI50-llama.cpp` fork) **677 GB/s**, stock llama.cpp q8_0 matvec
  **409.9 GB/s**. So `t/s ≈ 680 / model_GB` with a tuned gfx906 fork, `≈ 400 / model_GB` with stock
  llama.cpp. Two cards do **not** reliably double it (only 2× datapoint, Qwen3.8-27B Q6_K at 145 W, was
  slower than 1× Q8_0).
- **MoE, active ≤ 4 B** — kernel-bound, not bandwidth-bound. 60–90 t/s ceiling on one card regardless of
  card count. Anchors: Qwen3-30B-A3B Q4_0 63–80 t/s; Qwen3-Coder-30B-A3B Q4_K_M 66 t/s;
  Ornith-1.5-35B-A3B IQ4_XS 86 t/s (measured here, Vulkan, 180 W).
- **MoE, active 5–9 B** — 40–60 t/s across both cards at 45–55 GB.
- **MoE, active 10–16 B** — 25–40 t/s at 55–62 GB.
- **Dense 27–30 B + shipped drafter** (MTP head or DFlash sidecar) — 50–75 t/s. Drafter is the only way
  dense reaches the target.

So: 50–70 t/s means active ≤ 4 B at Q4 ≤ 25 GB, or a dense 30 B with an official drafter.

## 2. Why the bandwidth number is not 90 %

Never quote "1 TB/s" as available. The evidence, all from this box
(`results/runs/20261109T1402Z-d476e7-t4-bwm3`, `…T1406Z-d476e7-t1-fmt-canonical`):

| What | GB/s | % of 1 024 |
|---|---:|---:|
| Contiguous streaming read (no compute) | 849.5 | 83 % |
| Fused 10-slab expert stream | 743.6 | 73 % |
| Same slabs as 10 separate launches | 466.1 | 46 % |
| Dense decode, tuned fork (Qwen3.8-27B Q8_0) | 677 | 66 % |
| Stock llama.cpp q8_0 matvec | 409.9 | 40 % |
| iq1_m / iq3_xxs matvec | 128 / 156 | 13–15 % |

Per-weight cost by quant type (same shape, 32768×3072): q4_0 0.00148, iq4_nl 0.00156, q6_k 0.00250,
q8_0 0.00259, iq3_xxs 0.00246, q3_k 0.00319, iq1_m 0.00171 (µs/1 000 weights). GB/s falls as dequant math
rises — an ALU/issue signature, not a memory one. Practical consequences: **q4_0 is ~1.75× faster per weight
than q8_0** on a fixed model; fusing launches is worth +60 %; a drafter buys 1.5–2.5×.

## 3. Verify the architecture loads

```bash
strings ~/src/llama-build/bin-hiponly/libllama.so.0 | grep -x -e muse-glimmer -e kolibri1 -e laguna -e nemotron_h_moe -e mellum -e glm4moe -e kimi-linear -e step35 -e minimax-m2 -e qwen35moe
```

Arch names are hyphenated in the binary (`glm4moe`, `kimi-linear`, `minimax-m2`) even though the source uses
`LLM_ARCH_*` underscores. A hit proves registration only — a 20-minute load test proves the GGUF's tensors load.

## 4. Check quant viability before trusting a file size

K/I-quants need tensor rows divisible by 256. If `moe_intermediate_size % 256 != 0` (e.g. Nemotron 3.5
Lightning: 1856, 2688), every IQ2/IQ3/Q2_K request silently falls back to 4.5 bpw, so published "18 GB"
2-bit files are really 4.5 bpw. Check with:

```bash
python3 -c "import json,sys;c=json.load(open(sys.argv[1]));[print(k,c[k],c[k]%256) for k in ('hidden_size','intermediate_size','moe_intermediate_size') if c.get(k)]" config.json
```

## 5. Hardware levers: what is already pulled

Do not propose these without checking first — most are dead or already done on this box.

- **Memory overclock: impossible.** `pp_od_clk_voltage` empty, `ppfeaturemask 0xfff7bfff` (OD bit off),
  pp_table min/max all zero, MCLK fixed at 1 000 MHz.
- **Core clocks: already pinned** by `mi50-clock-lock.service` (DPM high, ordered after
  `mi50-power-cap.service`).
- **Power cap: 150 W standing**, 225 W hardware max. A previously authorized 200 W test failed at ~302 s and
  its authorization is consumed — do not present a cap raise as a free +9 %.
- **Fan: owned by `vifted.service`**, not CoolerControl (which reads inactive). Its PWM varies minute to
  minute — assert *ownership* in any proof, never a PWM/RPM value.
- **VRM clock collapse**: `mi50-vrmem-fix.service` (Tvr_memLimit 135) runs at boot; its effect on sustained
  runs is still unproven.
- **PCIe**: both cards x16; decode sends kilobytes per layer, so it is not a factor. Prefill/offload only.
- **IOMMU**: on (9 groups); `iommu=pt` is the one untried knob, worth 1–3 %.
- **CPU/RAM**: governor `performance`, DDR4 ~3000 at 63–72 GB/s — already optimal.
- **Firmware/VBIOS/ROCm**: no safe flash path; gfx906 is dropped upstream, so newer ROCm is not faster.

The remaining big lever is not hardware: **put the second card to work as capacity**. Ornith-1.5-122B went
17.59 → 34.11 t/s (1.94×) purely from making experts resident instead of CPU-offloaded.

## 6. Sources, in order

1. `llamaperf.com/gpu/amd-mi50-32gb` — per-model MI50 reports, incl. one from this box.
2. `llamaperf.com/best/local-llm-for-64gb-vram` — what people actually run at 48–64 GB.
3. `results/benchmarks.md`, `results/runs/` (microbench manifests), `results/RUNS.md` — our own runs, always preferred.
4. Model card + a GGUF repo card for size and drafter availability.

## 7. Report shape

Tier by achievable t/s (fast / with-drafter / both-cards / below-target), give the quant file and size per
model, state the quality evidence and whether it is vendor self-reported, and list rejected candidates with
the blocking reason (no arch, too big at 2 bpw, drafter missing). Never quote a t/s figure without saying
whose hardware it came from, and never quote a GB/s figure without saying which kernel produced it.
