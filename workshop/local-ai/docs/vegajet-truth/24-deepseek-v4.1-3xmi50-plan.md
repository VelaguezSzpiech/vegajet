# DeepSeek-V4.1-Flash on 3× MI50 32 GB — plan and evidence (2026-11-09, session 61057d)

Status: **research only. Nothing is built, downloaded, bought or measured here.** Every speed below is either
an external report (cited to the research log `results/research-log-mi50.md`, Q-ids) or labelled inference.

Audited 2026-11-09 by an independent agent with public-source checks; corrections applied. The auditor's claim
that the llamaperf id was wrong was itself checked and rejected: `<uuid>` is the
DeepSeek V4.1 MI50 report (page title, 2026-11-09).

## Bottom line

- **Measured on an MI50 elsewhere** (not on this machine):
  - 1× MI50 + 62 GB RAM: **23.0 t/s** decode and 170 t/s prefill, at **7,500 context**. Strata with private gfx906
    patches, IST-DAS 2.00 bpw, DSpark. llamaperf report `<uuid>` (Q272, Q413).
  - 3× MI50 on llama.cpp: **15–16 t/s**, with the *smaller* V4-0731 fully in VRAM (llamaperf `a56586f6…`; Q406,
    Q413).
- **The most promising route to 50+ t/s (inference, Q414):**
  - the ISTA-DASLab **GSQ-RCO "Coder"** build (192 of 384 experts kept);
  - **fully resident on 3× MI50**;
  - run by **Strata's DeepSeek engine (`strata-dsv41`)**, which first needs a gfx906 port.
- **Expected (inference):** **45–65 t/s**, and **~80 t/s on code** if DSpark works with a 3-card split at ~80 %
  acceptance. Anchor: Strata's docs report about 59 t/s for the Coder on 4× R9700, with all experts resident, at
  `--experts 5` (Q412).
- **Derived from the published rows (Q406–Q408), not measured:** no partially offloaded rig with ≤ 4 consumer cards
  reaches 80 t/s on V4.1. Every published row at or above 73 t/s holds the experts in ~190 GB or more of fast memory.

## Why the Coder fits 3 cards (Q409, Q412)

| Part | Size |
|---|---|
| Routed experts (7,680 × 8.60 MB) | 66.04 GB |
| Dense / shared / attention / head | 6.08 GB |
| DSpark drafter | ~8 GB |
| **Total weights** | **≈ 80.1 GB = 74.6 GiB** (~26.7 GB = 24.9 GiB per card) |
| KV per extra conversation (Strata docs) | 0.05 GB at 32K, **0.17 GB at 128K**, 0.68 GB at 512K |
| Engram table (IQ4_NL) | 110.6 GB, streamed from NVMe and row-cached. The cache figures (90.9 % of lookups without a disk read, 0.24 ms/token) are from Q412 only, not re-verified |

- **Headroom:** 3 × 32 GiB = 96 GiB = 103 GB. That leaves ~21 GiB before KV, compute buffers and runtime, and an
  estimated 15–18 GiB after them (inference).
- **Dense weights:** not duplicated across cards. Decode runs sequentially through the cards, so cards help by
  holding experts, not by running in parallel.
- **Quality cost (vendor):**
  - SWE-bench Verified 77.0 vs 81.2 for the full model.
  - LCB v6 88.57 vs 89.71.
  - Strata KL 0.397 / top-1 76.4 % overall: code 0.23, agent 0.20, English 0.48, multilingual 0.78.
  - **Good for code and agents, weak for prose and multilingual work.**

## Evidence table (external)

| Setup | Model | Decode t/s | Q |
|---|---|---|---|
| 1× R9700 32 GB, Strata | Coder | 22.8–25.6 (Q412); Strata's docs say "about 26" | Q412 |
| **4× R9700, Strata, all resident, 5 experts** | **Coder** | **59.2** | Q412 |
| 2× RTX PRO 6000, Strata, fully resident | 2.25 bpw | 98–116 (Q412 only; not re-found, though Strata's docs give ~100 on **one** RTX PRO 6000) | Q412 |
| 1× MI50 + 62 GB RAM, Strata (private patches) | 2.00 bpw | 23.0 | Q272 / Q413 |
| 3× MI50, llama.cpp, fully in VRAM | V4-0731 UD-IQ2_M | 15–16 | Q413 |
| 2× MI50 + 128 GB DDR3, Strata/Maya | V4-0731 IQ3_S | 19.5 (Q413 only, not re-verified) | Q413 |
| 1× RTX 3090: 192 / 128 / 96 / 64 GB RAM | UD-IQ2_XXS | 41 / 34 / 29 / 21 (41 re-verified on llamaperf; the rest from Q406) | Q406 |
| 1× RTX PRO 4500 32 GB + 128 GB RAM, FLE (CUDA) | hot/cold mix | 53.4 | Q406 |

## Engine facts (`strata-dsv41`, Q412)

- Separate binary from the Qwen engine; `MULTI_GPU.md` does not apply.
- **Accepted flags:**
  - `--gpus 0,1,2`;
  - the **environment variable** `DS4_SPLIT=a,b,c`: trunk layers per card. The drafter stays on the first card, the
    head goes on the last (`ds4_model.cu:3038`);
  - `--experts N`;
  - `--dspark on|off`, `--dspark-conf`;
  - `--max-context`, `--reserve-mib`, `--cpu-threads`, `--serve`.
- **Ignored or absent:** `--layer-split` is ignored. There is no `--pipeline-windows`, no `--kv int8`, and no
  tail-skip flag.
- **Packaged builds:** NVIDIA sm_86/89/120, plus AMD gfx1151 (RDNA3, Windows `hip-rdna3`) and gfx1200/1201
  (RDNA4). **There is no gfx906 package, and no gfx906 DeepSeek-V4.1 Strata run has been published.**
- **Unresolved conflict:** xxDoman's build prints `dspark: not loaded … on one device only (no split)`, while
  upstream main keeps the drafter on card 0 in a split (Q413). This decides whether ~80 t/s is possible.
- **MI50 multi-card env (from the 2× MI50 V4 run, Q413):** `ROCR_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES=0,1,2`.
  Without them it silently runs on one card.

## Candidate config (unbuilt, untested)

```
HIP_VISIBLE_DEVICES=0,1,2 ROCR_VISIBLE_DEVICES=0,1,2 strata-dsv41 --serve --pack <coder-pack> \
  --gpus 0,1,2 --max-context 131072 --experts 5 --dspark on --dspark-conf 0.65 \
  --cpu-threads 8 --reserve-mib 1024
# optional DS4_SPLIT=12,14,14 (fewer trunk layers on card 0, which also holds the drafter)
```

Fallback, proven slow: llama.cpp `xxdoman/llama-mi50-rocm7.2:v5` (b12128 loads `deepseek41`):

```
-ngl 99 --split-mode layer -ts 1,1,1 -ub 128 -b 256 -e HIP_VISIBLE_DEVICES=0,1,2
```

Expected 15–22 t/s.

## Hardware on this box (local `dmidecode -t 9`, `lspci`, 2026-11-09)

- **Slots:** the MI50 is in PCIE3 (x16) and the RTX 3070 in PCIE7 (x16). dmidecode lists PCIE7 as "Available",
  but lspci shows the card at <pci-43>. **PCIE1 (x8) and PCIE5 (x8) are free.**
  - Two more MI50s fit electrically. x8 is enough once all experts are resident, since only activations cross
    PCIe.
  - Card spacing and passive-card cooling are unverified.
- **RAM:** 64 GB installed (2×16 + 4×8), **2 empty DIMM slots**. The SMBIOS maximum is 512 GB; the realistic
  ceiling with DDR4 UDIMMs is lower (inference). On one card, RAM is itself a lever: the RTX 3090 rows above show
  21 → 41 t/s from 64 → 192 GB.
- **Power:** 3 × 100 W at the cap policy. 130–220 W changes decode by about 1 % on 2× MI50 (Q244, not re-verified).
  Measured here on 2026-11-09 by a74857: 225 W bought nothing on one MI50 for Flash-Next decode (22.04 vs 21.9 t/s at
  100 W).
- **Disk** (`lsblk`, `df`, `blkid`, 2026-11-09 ~13:25Z): the Coder (72.1 GB) + Engram (110.6 GB) + drafter (8 GB)
  ≈ **191 GB**. Free space by device:

  | Device | Mount / state | Free |
  |---|---|---|
  | Root NVMe (970 EVO Plus) | `/` | ~38 GB, ~26 GB once the Ornith download completes |
  | Toshiba NVMe | `$MNT/d` | ~25 GB, ~17 GB later |
  | Seagate HDD | `$MNT/g` | 162 GB |
  | Samsung 850 SATA SSD | `$MNT/h` | 182 GB |
  | Toshiba 1 TB **HDD** | `$MNT/e` | 713 GB; too slow for per-token Engram reads (inference) |
  | **SK hynix 256 GB NVMe (`nvme1n1`)** | **unmounted, no partition table or filesystem** (`blkid`/`wipefs` empty) | 238.5 GiB, blank |
  | Samsung 860 EVO 250 GB (`sdc`) | ext4, unmounted | — |

  - **The blank SK hynix NVMe is the natural home** for the Coder + Engram (~183 GB). Using it means partitioning
    and formatting, which **needs user approval**.
  - Deletions also need user approval.

## Next steps (in order; nothing approved yet)

1. **Port `strata-dsv41` to gfx906** on the current single MI50, following the q36 compat pattern
   (`results/ornith-strata-build-notes.md`). Test with the Coder partly offloaded, and gate correctness against
   llama.cpp v5. Also ask the author of the 1× MI50 V4.1 run (llamaperf report `<uuid>`)
   for their patches.
2. **Find ~191 GB of NVMe**: the blank `nvme1n1` (format needs approval), or deletions (approval). Then fetch the
   Coder with `scripts/fetch_hf_verified.sh`.
3. **Buy two MI50s (user decision), fit them in PCIE1/PCIE5,** and run the candidate config. A/B `--dspark on/off`
   and `--experts 5/6`, and check the placement lines.
4. **Cheaper alternative lever:** fill the 2 empty DIMM slots to raise RAM.
