# Rig policy and calibration (owner-approved 2026-12-11)

## Power and thermal policy (permanent)
- Power-cap ceiling on the reference 1200 W PSU: **200 W per MI50 for up to three cards; 150 W per MI50 only for four or more cards**. The calibrated three-card rig runs at 200 W per card (600 W total); do not lower this three-card baseline.
- Agent / harness / judge HBM (TMem) hard stop: **75 C** (`tools/vj_judge_rig.py` `TMEM_STOP_C`;
  `VJ_TMEM_STOP_C` can only lower it). That is 5 C below `mi50-guard`'s instant SIGKILL (>= 80 C HBM / edge / VR, >= 90 C junction);
  the firmware HBM limit is 94 C. RAS must stay at **0 UE / 0 DE** (any non-zero count is a hard stop).
- Routine Tier 3 sweeps run bounded bursts (3 x 48 tokens, 10 s idle between runs, 20 s between arms).

## Hot-VrMem card permanent fix (baseline state)
- Root cause of the 923 / 350 MHz clock pin: the hidden VrMem1 sensor (SMU metrics +50) idles at 111 raw against the
  stock `Tvr_memLimit` 115 (pp_table u16 at offset 522); ~20 s of sustained load crossed it.
- Host boot-time autosetup, keyed by the card's sysfs unique_id (never its PCI address): `Tvr_memLimit=135`, 200 W, then
  `pp_features` 0x18f0e2ff -> 0x18c0e2ff (VR0HOT / VR1HOT off). The other two cards stay stock (115 / 0x18f0e2ff).
- `mi50-vrmem1-watch --trip 128` trips the guard latch at raw >= 128 on that card (ordered After=mi50-autosetup only).
- Kernel cmdline `amdgpu.cwsr_enable=0`.
- Verified 2026-12-11: 200 s continuous Hy4 TP=3 decode, the fixed card at 1140 MHz memory clock throughout,
  ThrottlerStatus 0x0 on every SMU sample, VrMem1 peak 118, TMem peak 66 C, RAS 0 on all cards.

## Calibration (2026-12-11 19:30, all cards at 1140 MHz, 200 W caps, WARM)
Method: 30 s concurrent heat soak (TMem 65-69 C), then HBM-read calibration (`vegajet doctor --bench`) back to back
(runs 1 and 3; run 2 hit a doctor stream-dispatch fault, see below) and P2P (median of 7 x 100 x 4 MiB per ordered
pair, 1 s warm-up each, every copy read back and verified). RAS 0 UE / 0 CE / 0 DE before and after.
| Card | Link | mclk | HBM read (GB/s, run 1 / run 3) | TP=3 share |
|---|---|---|---|---|
| A | Gen3 x16 | 1140 MHz | 841.3 / 841.9 | 33.38 % |
| B (x8 slot) | Gen3 x8 | 1140 MHz | 841.5 / 840.8 | 33.33 % |
| C (hot-VrMem card, fixed) | Gen3 x16 | 1140 MHz | 841.2 / 839.7 | 33.29 % |
| Aggregate | | | 2522.4 (2.52 TB/s) | |

Card labels A/B/C correspond to the owner’s short labels `0c` / `45` / `48`, not device selectors. The warm means are 841.6 / 841.2 / 840.5 GB/s. Use `hw_profile.json` for the nearly symmetric TP=3 split (~33.3% each), not fixed weights.

P2P write over the peer-BAR AllReduce path (GB/s):
| src -> dst | GB/s | | src -> dst | GB/s |
|---|---|---|---|---|
| A -> C | 12.98 | | C -> A | 12.98 |
| A -> B | 6.88 | | B -> A | 6.85 |
| B -> C | 6.84 | | C -> B | 6.87 |
A <-> C run on x16 links (~82 % of Gen3 x16); every pair touching B is capped by its x8 slot (~87 % of Gen3 x8).

[Closed historical incident](STATE.md): run 2 returned sysfs estimates, not measured bandwidth. Exclude it from calibration. Zero RAS counts did not establish the cause.
