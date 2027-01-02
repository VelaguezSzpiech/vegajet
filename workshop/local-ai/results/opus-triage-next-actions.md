# Triage: which MI50 / RTX 3070 findings are worth implementing on this box

Written 2026-11-08 by a read-only triage agent. I loaded no models and did no GPU work. Every number comes from one of four places: an existing artifact in `results/`, a `scripts/ab_compare.py` run over those artifacts, the b12171 source tree (`~/src/llama.cpp`, read-only), or a cited public source. **[inference]** marks reasoning that nobody has measured. **ext** marks a measurement that was made somewhere other than this box.

## 1. Header

- **GPU A:** 1× MI50 32 GB (gfx906, VBIOS `113-D1631711-100`), capped at 100 W (`power1_cap_max` 225 W). Under load it is full: **32,744 MiB of 32,752 MiB** in the 68K MTP arm.
- **GPU B:** RTX 3070 8 GB, Gen3 x16, ReBAR on. It is **not idle**. Under load it uses 6,395–6,852 MiB (`nv_vram_mib`). Before any model loads, 1.6 GB is already taken by the display and a non-llama compute process (`hex`, 867 MiB). That leaves about **1.3–1.8 GB free**.
- **Host:** TR 1920X, X399 AORUS PRO, 62.7 GiB RAM in 6 of 8 slots (max 512 GB), `/dev/shm` 32 G, `$MNT/d` 18 GB free.
- **Software:** llama.cpp b12171 `80088fa` running in a ROCm 6.4.4 container plus CUDA 13. Model: Q2_0 `qwen4exp`, 2 shards. This is the only loadable quant on the box. MTP Q4_0 and DFlash Q4_0 heads are on disk.
- **Best measured decode on this box:**
  - 8K: **40.63 t/s**, MTP n-max 3, `-ncmoe 5`, cache 0. The turn JSON gives 38.03 / 40.63 / 42.44; `benchmarks.md` prints 38.09 / 40.70 / 42.55.
  - 68K: **29.88 t/s**, MTP n-max 3, `-ncmoe 6`, cache 0, KV q8_0.

> **What to do next, in one sentence:** make MTP n-max 3 with `-np 1` the default at every depth — at 68K it is **+81.1 %** against a matched no-draft control (16.50 → 29.88 t/s, `ab_compare` exit 0, peak power 156 vs 151 W). Then spend about 80 minutes of GPU time on the five actions in §3: (1) the 68K KV-type test (q8_0 looks like the depth tax), (2) the divergent-history correctness gate, (3) an n-max 4/5 sweep, which is suggested by a verify round whose cost is roughly fixed at ~124 ms, (4) an ngram-mod + MTP run on the edit fixture, and (5) reclaiming draft-context VRAM for the expert cache.

### New facts in this triage (they change verdicts)

| # | Fact | Evidence |
|---|---|---|
| N1 | **MTP n-max 3 at 68K is +81.1 % over a matched control.** The project's rule "MTP off at ≥68K" is wrong. | `ab_compare lean68k-nodraft-ctrl → mtp-n3-68k`: decode 16.50 → 29.88 (turns 28.47 / 29.88 / 30.14), prefill cold 228.57 → 218.42 (−4.4 %). Peak power 156 / 151 W. mclk [350, 1000, 1000] in both arms. In the decode window, median sclk is 1466 MHz for the control and 1317 MHz for MTP, so clocks favour the control. Both quality runs end on a `length` stop; see N7. |
| N2 | The old 68K MTP "regression" table compared against the **wrong control**. Its "no draft 236.3 / 22.8" row is the production config (f16 KV, `-ncmoe 4`, cache 1024), not the lean config (q8, `-ncmoe 6`, cache 0). Against the matched lean control, n-max 2 at p-min 0.85 was **+23.5 %**. | `ab_compare lean68k-nodraft-ctrl → mtp-68k-deploy2`: 16.50 → 20.38. **Gate FAIL** on power (156 vs 166 W). |
| N3 | **`--spec-draft-p-min` defaults to 0.00 in b12171**, not 0.85. The n-max 1 and n-max 2 arms set 0.95 and 0.85, which cut drafts to 1.28–1.32 tokens per round. The "n2 → n3" gain is partly a p-min change. | `common/common.h:335` `p_min = 0.0f`. Derived from turn JSON: drafted/rounds = 676/528 at 8K and 440/334 at 68K for n2. |
| N4 | **An MTP verify round costs about the same whether it drafts 1.3 or 3.0 tokens.** That makes n-max 4/5 the obvious next sweep. | Derived as rounds = generated − accepted. **68K:** 121.7 ms/round at n2 (1.32 drafted) vs 123.8 ms/round at n3 (2.98 drafted). **8K:** 72.3 vs 87.5 ms. A plain step is 60.6 ms at 68K and 37.95 ms at 8K. |
| N5 | **The lean 68K no-draft config is 28 % slower than production** (16.50 vs 22.85 t/s). Two of its changes are measured and explain about −8 %: two more CPU expert layers (≈ −3 %) and no cache (≈ −5 %). The remaining ≈ −20 % most plausibly comes from **q8_0 KV at depth** [inference]. At 8K, q8 KV cost only −3 %. | `lean68k-nodraft-ctrl` vs run 9 (`benchmarks.md` long-context table); the `-ncmoe 8` and cache rows in `benchmarks.md`. |
| N6 | **The `#28049` symptom (tokens accepted past EOG are retained) was not observed** in 9 MTP turns. In all 9, the slot's `n_tokens` equals prompt + generated − 1 exactly, prefix reuse shows `f_keep = 1.000`, and quality is PASS. | Logs of `mtp-n3-68k`, `best-mtp3-ub2048-nc6` and `mtp-n3-10k`, e.g. 68,877 = 68,267 + 611 − 1. |
| N7 | **Greedy output is not reproducible here, even with byte-identical flags.** `cache1024-ncmoe4-8k` and `graph-on-8k` diverge at character 513, and their turn-1 lengths are 1,463 vs 869 tokens. So token-exact comparison cannot verify speculative correctness, and every decode rate is measured on a different text. The matched 68K control failed quality only because turn 1 stopped at the 768-token cap (`finish_reason=length`). | Diff of the turn JSONs; `check_quality.py` output. |
| N8 | **PR #29523 is closed, not open.** Its author states "Generation is unaffected". The most it could recover here is our MTP prefill penalty, which is 4.4 % at both 8K and 68K. | GitHub API read of the PR (public); the two `ab_compare` runs above. |
| N9 | **The MoE cache can only live on the GPU that owns the layer.** With `-ts 42,6 -ncmoe N`, every CPU-expert layer belongs to ROCm0, so the 3070 gets no cache budget. | `src/llama-moe-cache.cpp:346-356, 385-406`. |
| N10 | 483 BF16 tensors are in the model. gfx906 has no MMF path, so BF16 matmuls with batch > MMVF go to hipBLAS/rocBLAS during prefill. This makes a rocBLAS tuning lever plausible for llama.cpp, not just for Strata. | Loader log (`type bf16: 483`); `ggml-cuda.cu:2275-2315`. |
| N11 | **`scripts/ab_compare.py` prints peak power but never prints `loaded_clock_ranges`,** although `benchmarks.md` and corpus §39 say it does. The clock gate has to be checked by hand; there is a one-liner in §3. | `ab_compare.py:130-136` |

Evidence grades used below: **A** = measured here, matched A/B that passes the power and clock gate. **B** = measured here but confounded, single-sample, or gate failed. **C** = an external measurement from a primary source. **D** = an external claim, title or opinion without a number. **I** = inference or arithmetic.

## 2. Verdict table

| finding | verdict | expected gain on THIS box | effort | risk | evidence grade |
|---|---|---|---|---|---|
| MTP `draft-mtp` n-max 3, ≤16K, `-np 1` | **IMPLEMENT NOW** | decode **+54.2 %** (26.35 → 40.63), prefill −4.4 % | flags only | qwen4exp rollback hazards. Covered for append-only multi-turn by N6; divergent history is untested (action 2) | A (power 139 / 140 W) |
| MTP n-max 3 at 68K | **IMPLEMENT NOW** | decode **+81.1 %** vs matched lean control (16.50 → 29.88); **+31 %** vs production no-draft 22.85 (different config) | flags only | same as the row above; the MI50 has 8 MiB of VRAM headroom | A (N1) |
| Rule "MTP on ≤16K, off ≥68K" | **REJECT (evidence contradicts)** | n/a: retiring it gains the row above | edit docs | none | A (N1, N2) |
| qwen4exp speculative hazards (#28049, #28019, #28425, #28286) | **TEST (cheap, high information)**: divergent-history gate (action 2) | protects the +54–81 %; no speed effect | 15 min | `-np >1` stays forbidden (#28286, ext) | B (N6) + C |
| MTP n-max 4 / 5 at p-min 0 | **TEST (cheap, high information)** | +5…17 % at 8K; +12…30 % at 68K [inference, N4] | 15 min | acceptance may decay faster than the geometric model assumes | I |
| `--spec-draft-p-min 0.85` (setting used in the n2 runs) | **REJECT (evidence contradicts)** | keep the default 0.00. It cut drafts to 1.3 per round (N3) | none | none | B |
| KV q8_0 at 68K (suspected depth tax) | **TEST (cheap, high information)** (action 1) | +10…25 % decode at 68K if the residual −20 % is the KV type [inference, N5] | 20 min | f16 needs ~0.7–0.85 GB more on ROCm0, paid for with `-ncmoe 8` (≈ −3 %) | B / I |
| DFlash (`draft-dflash`, n-max 3) | **REJECT (evidence contradicts)** | **−22.6 %** (20.40 vs 26.35). Of 5 DFlash launches, 3 crashed (rc 139), 1 was refused (`--spec-draft-block-size` rejected) and 1 completed | — | crashes | B (power gate FAIL, 147 vs 139 W) |
| `GGML_CUDA_DISABLE_GRAPHS=1` | **TEST (only after MTP config is frozen)** | 0 ± 4 %. External claim +4 % plain, +2 % with MTP (Castagna, single source) | 25 min (A/B/A/B, 5 reps) | low | B: the existing pair is inconclusive (power 122 vs 129 W) |
| Prefill-only ubatch (#23262) | **TEST (only after a rebuild with a patch)** | gain comes from a different build. Bounded by our measured `-ub 1024 → 2048` effect of **+7.6 % prefill**, because ub 4096 added only 0.5 % more | patch an unmerged RFC | rebuild drift | D; flag absent in b12171 |
| `-sm cost` (#26922) | **TEST (only after a rebuild from a fork or newer upstream)** | gain comes from a different build. External +3–4 % TG, which is **below our 5 % bar**, so even a clean run could not adopt it | rebuild | rebuild drift | D; enum is `{none,layer,row,tensor}` (`arg.cpp:2788`) |
| gfx906 rocBLAS / Tensile solution table | **TEST (only after a rocBLAS trace shows BF16 GEMMs are a material share of prefill)** | external +9–24 % prefill (Strata image). On llama.cpp it applies only to the BF16 GEMMs (N10): 0…+10 % prefill [inference] | 1–2 h | **Tensile ABI unstable; never mix builds** (#19442, ext) | D / I |
| `--moe-cache-cpu-share` (#30966) | **TEST (only after a rebuild)** | gain comes from a different build. The "2.2×" was measured against `--fit`, not against `--moe-cache-mib`. Unknown here | rebuild | rebuild drift | D; absent in b12171 |
| Draft-context VRAM trim (`--spec-draft-n-ubatch`) → spend on `--moe-cache-mib` or f16 KV | **TEST (cheap, high information)** (action 5) | frees ≥200 MiB [inference]. The cache was worth **+5–6 %** at `-ncmoe 4` and **+20 %** at `-ncmoe 10` | 20 min | slower draft catch-up could cost prefill | B / I |
| `--spec-type draft-mtp,ngram-mod` on edit-shaped work | **TEST (cheap, high information)** (action 4) | 0…+50 % on edit turns [inference]. External: 18 → 40 t/s on code edits, 99 % acceptance | 10 min | how b12171 combines the two types is undocumented | C (ext) + B (our ngram +3 % was on a non-edit prompt) |
| `-ub 2048` | **TEST (only after VRAM is freed under MTP)** | prefill **+7.6 %** (295.5 → 318.0), decode flat (no draft). With MTP at `-ncmoe 6`: prefill +6.8 %, decode −1.6 % | flag | **OOM** with MTP at `-ncmoe 5` (rc 139) | B (power 122 vs 142 W) |
| Strata `--kv-resident` | **IRRELEVANT (wrong config/arch)** | none. It is a Strata flag; llama.cpp already keeps the whole KV in VRAM (`-nkvo` measured −65 %). Single-card external −10 % | — | — | C (yxhpy, ext) |
| Strata `--pipeline-windows 2` | **PARK (needs hardware)** | needs ≥2 same-vendor GPUs in one Strata process. External +11.3 … +36 % | — | — | C (ext, conflicting magnitudes) |
| `-ot` per-tensor placement (general) | **TEST (only after actions 1–2)** | output head to CPU measured **−13 %** (reject); token_embd to CPU neutral; experts to CUDA0 (`-ts 47/1`) **+3.2 % decode, +14 % prefill**, one confounded sample at d0 | flags | **`-ot` disables pipeline parallelism** (`llama-context.cpp:311-317`); #27763 garbage above ~8 CUDA layers | B |
| CPU-resident experts onto the 3070's "~6.5 GB unused VRAM" | **REJECT (evidence contradicts)** | the premise is false: 1.3–1.8 GB is free, enough for about 2 layers of experts (675 MiB each), so at best ≈ +3 % [inference from the ncmoe slope]. The MoE cache cannot use the 3070 at all (N9) | — | — | B (`nv_vram_mib` in every mixed summary) |
| `gpu-unlock` on the 3070 | **IRRELEVANT (wrong config/arch)** | ≈ 0. Decode uses int8 MMQ/MMVQ, which run at 1.00× unlocked. The 3070's BF16 prefill GEMMs cover 6 of 48 layers, and the pipeline is bound by the 42-layer MI50 stage [inference] | kernel module | host freeze reported (#303, ext) | C (ext) / I |
| Build with `-DGGML_CUDA_NO_PEER_COPY=ON` | **IRRELEVANT (wrong config/arch)** | none. It works around gfx906↔gfx906 HIP peer-copy crashes on 4× MI50; our only peer hop is AMD→NVIDIA, which is host-staged. Revisit at card #2 | rebuild | — | C (Furnace, ext) |
| PD (prefill/decode) split | **PARK (needs hardware)** | external 32K TTFT ~80 → 22.5 s. Blocked by all of: card #2 (34 GB of experts must sit on the decode side), Strata-only (llama.cpp #21266 open), `/dev/shm` 32 G < 38.7 G, and an amdgpu SVM count 3.5 GB short | days | Strata needs one GPU vendor | C (MarcoTool, ext) |
| Strata engine swap, 1 card | **REJECT (evidence contradicts)** | decode **21.75 / 20.60** (8K / 68K) vs llama.cpp MTP **40.63 / 29.88**. Its one win is prefill **347.7 vs 218–236** at 68K, and there is no KV hand-off to llama.cpp | — | — | B (single runs) |
| ROCm version change (6.4.4 → 7.x or 6.1) | **TEST (only after the MTP config is frozen)** | unknown, 0 ± 30 %. The "+20–30 %" is a video title; the opposing claim (6.1 is fastest) is opinion. ROCm 7.0 dropped MI50 | half a day+ (rebuild HIP+CUDA in a new image; `7.14-complete` lacks gfx906 Tensiles) | `SOLVE_TRI`/`strsm` failure on GDN models under 7.x | D |
| Vulkan backend | **REJECT (evidence contradicts)** | Vulkan 5.64 t/s on this box (old `-ngl 20` config); external 8.7× decode penalty for MoE on RADV | — | — | B + C |
| IQ3_XXS / IQ3_S quants | **PARK (needs hardware)** | n/a today: neither is on disk. Packs are ~75.8 / 83.6 GB against 18 GB free; IQ3_S fails at ~64 GB RAM (#4116, ext); equal residency needs card #2 | disk + RAM + card | — | C (ext) |
| Second MI50 32 GB | **PARK (needs hardware/approval)** | llama.cpp: removes all CPU experts and frees ~1 GB for f16 KV, cache, MTP: +5…15 % [inference]. Strata at full residency: 50–75 t/s on external 2×16 GB rigs | purchase (~$200–250, ext) | P2P on an AMD host unproven (B6) | I + C |
| 96 GB RAM (+2×16 GB) | **PARK (needs hardware/approval)** | ≈ 0 for single-card llama.cpp (MemAvailable 56 GB, 42 GB page cache). It only clears the PD-split SVM gate, which also needs card #2 | purchase | DIMM mixing | I |
| P2P / Infinity Fabric | **IRRELEVANT (wrong config/arch)** | none. There is no cross-vendor P2P. IF needs 2 AMD cards plus an unobtainable bridge, and it only pays for TP, which qwen4exp lacks (`LLAMA_SPLIT_MODE_TENSOR not implemented`) | — | — | C |
| `--cpu-mtp` (PR #29620) | **REJECT (evidence contradicts)** | none. It is absent in b12171. A CPU-resident draft measured **7.26 t/s** vs 27.8 baseline, and the hybrid it enables (draft experts on CPU) is already in use via `-ncmoed 1` in every MTP run | — | — | B |
| MTP catch-up fix PR #29523 | **REJECT (evidence contradicts)** | ≤ +4.6 % prefill (recovering our 4.4 % penalty is below the bar) and 0 decode (author: "Generation is unaffected"). The PR is **closed**, and its K/V-only reserve is qwen35-only | port a closed PR | rebase onto b12171 | C (N8) |
| Two-stage QSA top-k (Strata #3987) ported to llama.cpp | **TEST (only after a profiler works)** | external +4 % at 258K; ≤ a few % at 68K [inference]. rocprofv3 fails here (errno 22) | custom kernel | — | C (single source) |
| Drafter on the 3070 (`-devd CUDA0`) | **REJECT (evidence contradicts)** | MTP Q4_0 head **OOM** on CUDA0 (1,746 MiB); DFlash on CUDA0 crashed (rc 139) | — | — | B |
| Remove the 3070 from the chain (MI50-only) | **REJECT (evidence contradicts)** | mixed is **+9.3 % decode / +11.3 % prefill**. Caveat: the MI50-only arm had to use `-ncmoe 10` | — | — | B (confounded by placement) |
| Power cap above 100 W | **PARK (needs hardware/approval)** | matched d0: 100 → 150 W = **+4.3 %** decode (29.11 → 30.37), flat above 150 W. 125 W pins at ~357 s in a soak; 225 W hits a 90 °C junction in 88 s | sysfs write | DPM0 pin, thermal | B |
| Furnace fork | **IRRELEVANT (wrong config/arch)** | its repack path excludes Q2_0, our only quant; the measured −38 % decode was on Q2_0 | — | — | B + C |
| TP engines (mi50grad, `-sm tensor`, `-sm row`) | **IRRELEVANT (wrong config/arch)** | `-sm row` blocked (`ROCm0 does not support split buffers`); TP not implemented for MoE/hybrid | — | — | B |

## 3. The next five actions, in order of expected value per hour

### Common preconditions for every action

- `python3 scripts/guard.py` is running, and `run/heartbeat` is less than 5 s old.
- The cap reads 100 W: `cat /sys/class/drm/card1/device/hwmon/hwmon*/power1_cap` returns `100000000`.
- MI50 edge, junction and HBM are all below 60 °C. The harness asserts this.
- Port 18110 is free.
- **The peer that currently owns the GPU has released it.**

**Harness:** `scripts/mi50-flash-test.py`. This is the script that wrote every `flash-*.summary.json`. **It lives in `/tmp`; copy it to `scripts/` before any reboot.** Each run writes `results/flash-<UTCstamp>-<label>.*`.

**Gate procedure for every A/B.** Run `python3 scripts/ab_compare.py <A> <B>`. Then accept the pair only if all four hold:

1. Peak power within ±5 W.
2. Identical mclk ranges, and median sclk within 100 MHz.
3. `check_quality.py` PASS on both arms (a T1 FAIL with `finish_reason=length` is the cap artifact from N7; record it, do not count it).
4. A decode delta of at least 5 %.

`ab_compare.py` now prints `sclk`/`mclk` ranges and enforces a directional admissibility gate (fixed after this
report was drafted; N11 resolved). It decides admissibility by asking whether the **winner had better
conditions** — more power or a higher median clock — so a winner that ran hotter still counts as structural
evidence. Exit 4 means the pair is not admissible. Cross-check by hand with:

```bash
python3 -c "import json,sys;[print(p,(s:=json.load(open(p+'.summary.json')))['peaks']['power_w'],s['loaded_clock_ranges']) for p in sys.argv[1:]]" results/flash-<A> results/flash-<B>
```

### Action 1 — 68K KV-type test under MTP (startable today, no approval)

**Arm 1a** (deployable candidate): MTP n3 with f16 KV. `-ncmoe 8` frees ~1,350 MiB to pay for the ~675–844 MiB that f16 KV adds on ROCm0.

```bash
python3 scripts/mi50-flash-test.py --mode server --mixed --label mtp-n3-68k-f16-nc8 \
  --ncmoe 8 --split 42,6 --ctx 73728 --cap 100 \
  --request results/flash-20261108-68k.request.json \
  --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
python3 scripts/ab_compare.py results/flash-20261108-172909-mtp-n3-68k results/flash-<stamp>-mtp-n3-68k-f16-nc8
```

**Arm 1b** (single-factor causal check, no draft): same as the existing control except for the KV type.

```bash
python3 scripts/mi50-flash-test.py --mode server --mixed --label lean68k-f16-nodraft \
  --ncmoe 6 --split 42,6 --ctx 73728 --cap 100 \
  --request results/flash-20261108-68k.request.json --extra "--moe-cache-mib 0 -ub 1024"
python3 scripts/ab_compare.py results/flash-20261108-173543-lean68k-nodraft-ctrl results/flash-<stamp>-lean68k-f16-nodraft
```

**Prediction:**

- 1b: decode median **≥ 18.2 t/s** (+10 % over 16.50).
- 1a: decode median **≥ 32.9 t/s** (+10 % over 29.88). This is net of ≈ −3 % for the two extra CPU expert layers.

**Falsified if** 1b is below 17.3 (+5 %). In that case KV type is not the depth tax. Keep q8 and look at cache and ncmoe interactions at depth instead. If 1a OOMs at load, the VRAM arithmetic is wrong; record the peak `vram_mib`.

**Gate:** the standard procedure. Arm 1a is compared with `mtp-n3-68k` (151 W) and arm 1b with `lean68k-nodraft-ctrl` (156 W). One run per arm; each run gives 3 turns as reps.

**Runtime:** about 9 min per arm (~300 s prefill, ~60 s decode, load, cooldown to < 60 °C), so **~20 min**.

**Why first:** 68K is the real workload depth. The candidate gain is +10–25 %, and the prior evidence conflicts. Our numbers point at q8 KV, while DByte308 (ext) says f16 K is 2.5× slower on gfx906. A conflict is exactly where a single measurement is worth the most.

### Action 2 — Divergent-history correctness gate for MTP (required before agentic clients use it)

The existing 3-turn harness only appends to the history. Agentic clients often drop `reasoning_content`, which forces a prefix divergence that the recurrent state of qwen4exp must survive (#28425). Run the same 2-turn script against an MTP server and against a no-draft server.

Start the MTP server. For the no-draft arm, use the same command without the last 4 flags and with `--name mi50-divergent-nodraft`, and send logs to `/tmp/divergent-nodraft.log`.

```bash
sudo -n docker run --rm --name mi50-divergent-mtp --network host --user 1000:1000 --group-add 992 --group-add 44 \
 --device=/dev/kfd --device=/dev/dri -v $HOME/src/llama.cpp/build/bin:/bin-llama:ro -v $MNT/d/LocalAI/models:/models:ro \
 --device=/dev/nvidia0 --device=/dev/nvidiactl --device=/dev/nvidia-uvm -v /usr/local/cuda:/usr/local/cuda:ro \
 -v /usr/lib/x86_64-linux-gnu/libcuda.so.615.71.09:/driver/libcuda.so.1:ro \
 -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.615.71.09:/driver/libnvidia-ptxjitcompiler.so.1:ro \
 -e LD_LIBRARY_PATH=/bin-llama:/opt/rocm-6.4.4/lib:/usr/local/cuda/targets/x86_64-linux/lib:/driver \
 --entrypoint /bin-llama/llama-server sha256:518cb8e6d34c833a4fac0062b9f451254ab550ffbf8bf429109c167710bda52c \
 -m $AI_MODELS/flash-next/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf -dev ROCm0,CUDA0 -ngl 99 -ncmoe 5 \
 -lm mmap -lzm on -fa on -t 16 -b 2048 -ub 1024 -sm layer -ts 42,6 -tb 16 -c 12288 -np 1 --fit off --jinja \
 --host 127.0.0.1 --port 18111 --moe-cache-mib 0 -lv 5 \
 --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3 \
 > /tmp/divergent-mtp.log 2>&1 &
```

Wait until `curl -s 127.0.0.1:18111/health` returns `ok`, then run the client:

```bash
python3 - mtp <<'EOF'
import json,sys,urllib.request
U='http://127.0.0.1:18111/v1/chat/completions'
def call(b): return json.load(urllib.request.urlopen(urllib.request.Request(U,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800))
q=json.load(open('$HOME/local-ai/results/flash-20261108-8k.request.json'))
r1=call(q); m=r1['choices'][0]['message']
q['messages'].append({'role':'assistant','content':m['content']})   # reasoning dropped -> prefix diverges
q['messages'].append({'role':'user','content':'[quote removed]'})
q['max_tokens']=1536; r2=call(q); c=r2['choices'][0]['message']['content'] or ''
print('T1',r1['timings']['predicted_per_second'],'T2 prompt_n',r2['timings']['prompt_n'],'cache_n',r2['timings'].get('cache_n'),'tg',r2['timings']['predicted_per_second'],'finish',r2['choices'][0]['finish_reason'])
print('T2 constants 7 & 1536 present:', '7' in c and '1536' in c, '| unittest present:', 'unittest' in c)
json.dump([r1,r2],open(f'/tmp/divergent-{sys.argv[1]}.json','w'))
EOF
grep -E "f_keep|checkpoint|forcing full prompt" /tmp/divergent-mtp.log | tail -5; sudo -n docker kill mi50-divergent-mtp
```

**Prediction:**

- Both arms answer T2 with the constants 7 and 1536 and a `unittest` suite, and finish with `stop`.
- Both logs show `f_keep < 1.000` and then either a restored checkpoint or "forcing full prompt re-processing". The MTP arm handles it the same way as the no-draft arm.

**Falsified (hazard confirmed) if** the MTP arm crashes, emits duplicated or garbled text, or fails the constants check while the no-draft arm passes. In that case, restrict MTP to append-only clients until the `nickmatteo` patch `0014` is ported.

**Gate:** correctness only, so no 5 % bar. Record T2 `prompt_n` in both arms. If it is the full ~8.6K, every divergent turn re-prefills; at 68K that costs ~5 minutes per turn.

**Runtime:** ~15 min.

### Action 3 — MTP draft-depth sweep at 8K (n-max 3 / 4 / 5 / 3, interleaved)

Run the four arms in this order, with labels `mtp-n3-rep`, `mtp-n4`, `mtp-n5`, `mtp-n3-rep2`, setting `N` to 3, 4, 5, 3:

```bash
python3 scripts/mi50-flash-test.py --mode server --mixed --label mtp-nN \
  --ncmoe 5 --split 42,6 --ctx 10240 --cap 100 \
  --request results/flash-20261108-8k.request.json \
  --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max N --spec-draft-p-min 0"
python3 scripts/ab_compare.py results/flash-<stamp>-mtp-n3-rep results/flash-<stamp>-mtp-n4   # repeat for n5
```

**Prediction:** n4 median **≥ 42.7 t/s** (+5 % over n3's 40.63), with n5 at least as high as n4. The model, derived from N4: per-position acceptance ≈ 0.88 at 8K, tokens per round 3.33 → 3.93 (n4) → 4.46 (n5), and round cost 87.5 ms plus 1–9 ms per extra drafted token. That gives 40.7–44.4 t/s for n4 and 42.3–49.8 t/s for n5.

**Falsified if** n4 and n5 both land below 42.7 t/s. Then round cost scales with draft length here as it did in DByte308's report (ext, optimum n = 2–3), and n3 stays.

**Gate:** the two n3 repeats must agree within 5 %; if they don't, discard the session as noisy. Peak power must be within ±5 W of the n3 repeats.

**Follow-up:** if n4 or n5 wins, repeat that single n-max at 68K on the winner of action 1 (9 min). The predicted gain there is larger (+12…30 %), because the 68K round cost is flatter: 121.7 vs 123.8 ms.

**Runtime:** about 4 min per arm × 4, so **~16 min**.

### Action 4 — ngram-mod stacked on MTP for edit-shaped turns

The fixture `results/edit8k.request.json` exists (unified-diff edit task, temperature 0) but has never been run. Run two arms:

```bash
python3 scripts/mi50-flash-test.py --mode server --mixed --label edit-mtp3 --ncmoe 5 --split 42,6 --ctx 10240 --cap 100 \
  --request results/edit8k.request.json \
  --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
python3 scripts/mi50-flash-test.py --mode server --mixed --label edit-mtp3-ngram --ncmoe 5 --split 42,6 --ctx 10240 --cap 100 \
  --request results/edit8k.request.json \
  --extra "--moe-cache-mib 0 -ub 1024 --spec-type draft-mtp,ngram-mod --spec-ngram-mod-n-max 4 -md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf -ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
```

`--spec-type` takes a comma-separated list (`arg.cpp:4289-4292`).

**Compare turn 1 only.** The harness's turns 2 and 3 ask pagination questions that do not fit this fixture.

**Prediction:** turn-1 decode for `edit-mtp3-ngram` is **≥ +10 %** over `edit-mtp3`. External reference: 18 → 40 t/s on edits with 99 % acceptance, on an RTX 3060 without MTP.

**Falsified if** the gain is within ±5 % or negative, or if the server refuses the type combination. In either case, record "not effective / not supported in b12171" and keep MTP alone.

**Gate:** power within ±5 W, and the diff output must apply. Check the hunk by eye; there is no automated checker for this fixture.

**Runtime:** ~10 min.

### Action 5 — Reclaim draft-context VRAM, then spend it on the expert cache at 68K

Run the winner of action 1 with `--spec-draft-n-ubatch 128 -lv 5` added to `--extra` (label `<winner>-dub128`). Then read the draft context's `sched_reserve: ... compute buffer size` lines in its log, and its peak `vram_mib` in the summary. If at least 400 MiB was freed, run a third arm that also adds `--moe-cache-mib 512` (label `<winner>-dub128-c512`).

Commands: action 1's harness line with those flags appended.

**Prediction:**

- The `-dub128` arm's peak MI50 VRAM drops by **≥ 200 MiB** at prefill within ±5 %. For scale, the main ROCm0 compute buffer at `-ub 1024` is 556.7 MiB (audit-graphs log); the draft-context buffer has never been logged [inference].
- The `-c512` arm decodes **≥ +3 %** faster. Cache 1024 was worth +5–6 % at `-ncmoe 4` and +20 % at `-ncmoe 10`.

**Falsified if** less than 200 MiB is freed, or prefill drops more than 5 % (draft catch-up in 128-token batches).

**Gate:** standard.

**Runtime:** ~20 min.

**Total for all five actions:** ~80 min of GPU time, all at the 100 W cap, with no purchase and no approval needed.

## 4. What was rejected and why

- **MTP off at ≥68K:** matched lean control 16.50 vs MTP n3 29.88 t/s (+81.1 %, `ab_compare` exit 0, power 156 vs 151 W). The old table compared against a different config (N2).
- **`--spec-draft-p-min 0.85` / `0.95`:** the default is 0.00 in b12171. The non-default values cut drafted tokens to 1.28–1.32 per round, which wastes a verify round costing ~72–124 ms.
- **DFlash:** 20.40 vs 26.35 t/s (−22.6 %). Of 5 launches, 3 crashed with rc 139, 1 was refused because of the block-size flag, and only 1 completed. The reference `--spec-draft-block-size` is absent from b12171. Reopen only on a build that has block-size and with a run that does not crash.
- **3070 "~6.5 GB unused VRAM" for experts:** the measurement shows 6,395–6,852 MiB in use under load, and 1.6 GB is taken by the display plus `hex` before any model loads. The MoE cache cannot be placed on the 3070 for MI50-owned layers (`llama-moe-cache.cpp:346-356`). Reopen if the 3070 is freed of the display and other processes: that recovers about 1.6 GB, for roughly 3 GB free in total.
- **`--kv-resident`:** a Strata flag. llama.cpp already keeps the KV in VRAM; the opposite (`-nkvo`) measured −65 %.
- **`gpu-unlock`:** the gated paths (FP16/BF16 with FP32 accumulate) are not on our decode path. The decode path is int8 MMQ/MMVQ, which runs at 1.00× (ext). For prefill, the MI50 stage (42 of 48 layers) bounds the pipeline. Reopen only if the 3070 gets a GEMM-heavy role, for example a separate dense model.
- **`-DGGML_CUDA_NO_PEER_COPY=ON`:** fixes MI50↔MI50 peer-copy crashes. With one MI50 there is no such copy. Reopen at card #2.
- **Strata on one card:** 21.75 t/s (8K) and 20.60 t/s (68K), vs llama.cpp MTP 40.63 / 29.88. Reopen at card #2, where full residency is reachable.
- **Vulkan:** 5.64 t/s measured here; external 8.7× decode penalty on MoE.
- **`--cpu-mtp`:** absent from b12171. A CPU-resident draft measured 7.26 t/s, and `-ncmoed 1` already provides the GPU-dense / CPU-experts hybrid.
- **PR #29523:** closed, "Generation is unaffected", and the maximum prefill recovery (4.4 %) is below the 5 % bar.
- **Drafter on the 3070:** the MTP head OOMs on CUDA0 (1,746 MiB) and DFlash crashed there.
- **Dropping the 3070:** MI50-only is −8.5 % decode (25.52 vs 27.89) and −10.2 % prefill (265.5 vs 295.5). The MI50-only arm had to use `-ncmoe 10` with cache 2048, the only legal config, so placement changed too.
- **Output head on CPU via `-ot`:** −13 % decode (24.88 vs 28.65).
- **Furnace:** it does not repack Q2_0, which is our only quant.
- **TP / `-sm row` / `-sm tensor`:** `ROCm0 does not support split buffers`, and `LLAMA_SPLIT_MODE_TENSOR` is not implemented for MoE/hybrid architectures.

## 5. What I could not determine

| Gap | Observation that would close it |
|---|---|
| Whether q8_0 KV causes the ≈ −20 % residual 68K tax (N5). Both our cross-config subtraction and DByte308's "f16 K 2.5× slower" are indirect. | Action 1, arm 1b (single factor) |
| What makes up the ~124 ms MTP verify round at 68K: catch-up sync, draft-graph re-record (the mechanism PR #29523 describes), QSA verify, or CPU-expert drafting | Per-op timing. rocprofv3 dies at SDK finalize (mmap errno 22), so this needs a working profiler, or timestamps from `GGML_SCHED_DEBUG` / `-lv 5` around draft and verify |
| Whether MTP survives divergent histories with `-np 1` | Action 2 |
| How large the draft context's compute buffer is | Action 5 (`-lv 5` `sched_reserve` lines). The draft context was never logged at verbosity 3. |
| Whether rocBLAS BF16 GEMMs are a material share of prefill (N10) | One 8K prefill with `ROCBLAS_LAYER=2` (call log) plus `rocblas-bench` on the logged shapes |
| Whether greedy output can be made reproducible. Identical-flag runs diverge at character 513, so speculative correctness cannot be token-checked. | Two identical no-draft runs with `-np 1 --temp 0` and graphs disabled. If they still diverge, rely on content checks only. |
| What `hex` (867 MiB on the 3070) is, and whether it may be stopped | Owner decision; stopping it would be worth about 1 more layer on the 3070 (#27763 allows ≤ 8) |
| Second-MI50 gain under llama.cpp, as opposed to Strata | Needs the card. My +5…15 % is extrapolated from the measured ncmoe slope |
| Draft-depth behaviour beyond n-max 3 on this model | Action 3 |
| Whether `--spec-type draft-mtp,ngram-mod` combines usefully in b12171 | Action 4 |

## Provenance and caveats

- The turn JSON values for the n3 8K run (38.03 / 40.63 / 42.44) differ slightly from `benchmarks.md` (38.09 / 40.70 / 42.55). I used the JSON.
- The parent's note "best = `-ncmoe 6 --moe-cache-mib 1024 -ub 2048` + MTP n3" does not match any artifact. `best-mtp3-ub2048-nc6` has `--moe-cache-mib 0` and decodes 36.74 / 40.12 / 39.98 at prefill 294.2.
- Public sources read for this report: only PR #29523 (via GitHub API). No private context was sent anywhere.
