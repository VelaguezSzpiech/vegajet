# Rig policy and calibration (owner-approved 2026-12-11)

## Power and thermal policy (permanent)
- PSU: 1200 W. Power cap: **200 W per MI50** on all three cards (`/etc/workstation/gpu-power.conf`,
  3 x 200 W = 600 W). Do not propose or apply 150 W downgrades.
- Agent / harness / judge HBM (TMem) hard stop: **75 C** (`tools/vj_judge_rig.py` `TMEM_STOP_C`, override
  `VJ_TMEM_STOP_C`). That is 5 C below `mi50-guard`'s instant SIGKILL (>= 80 C HBM / edge / VR, >= 90 C junction);
  the firmware HBM limit is 94 C. RAS must stay at **0 UE / 0 DE** (any non-zero count is a hard stop).
- Routine Tier 3 sweeps run bounded bursts (3 x 48 tokens, 10 s idle between runs, 20 s between arms).

## Hot-VrMem card permanent fix (baseline state)
- Root cause of the 923 / 350 MHz clock pin: the hidden VrMem1 sensor (SMU metrics +50) idles at 111 raw against the
  stock `Tvr_memLimit` 115 (pp_table u16 at offset 522); ~20 s of sustained load crossed it.
- Host boot-time autosetup, keyed by the card's sysfs unique_id (never its PCI address): `Tvr_memLimit` 135, 200 W, then
  `pp_features` 0x18f0e2ff -> 0x18c0e2ff (VR0HOT / VR1HOT off). The other two cards stay stock (115 / 0x18f0e2ff).
- `mi50-vrmem1-watch` trips the guard latch at raw >= 128 on that card (ordered After=mi50-autosetup only).
- Kernel cmdline `amdgpu.cwsr_enable=0`.
- Verified 2026-12-11: 200 s continuous Hy4 TP=3 decode, the fixed card at 1140 MHz memory clock throughout,
  ThrottlerStatus 0x0 on every SMU sample, VrMem1 peak 118, TMem peak 66 C, RAS 0 on all cards.

## Calibration (2026-12-11, post-fix, 200 W caps, WARM)
Method: 30 s concurrent heat soak on all cards (TMem 64-70 C), then `vegajet doctor --bench` three times back to back
(median shown; runs agreed within 0.2 %) and `tests/bench_p2p_bw.cpp` (median of 7 x 100 x 4 MiB per ordered pair,
1 s warm-up each, every copy read back and verified). Cards named by role (A, B, C in KFD order).
| Card | Link | mclk | HBM read (GB/s) | TP=3 share |
|---|---|---|---|---|
| A | Gen3 x16 | 1140 MHz | 839.9 | 34.66 % |
| B (x8 slot) | Gen3 x8 | 1000 MHz | 743.8 | 30.69 % |
| C (hot-VrMem card, fixed) | Gen3 x16 | 1140 MHz | 839.7 | 34.65 % |
| Aggregate | | | 2423.4 (2.42 TB/s) | |

B's lower HBM figure is its 1000 MHz memory clock (743.8 / 839.8 = 0.886 ~ 1000 / 1140); the pin came from the
previous, CE-prone card in that slot. Raising the replacement to 1140 MHz is staged for owner approval.

P2P write over the peer-BAR AllReduce path (GB/s):
| src -> dst | GB/s | | src -> dst | GB/s |
|---|---|---|---|---|
| A -> C | 13.06 | | C -> A | 13.04 |
| A -> B | 6.88 | | B -> A | 6.86 |
| B -> C | 6.84 | | C -> B | 6.88 |
A <-> C run on x16 links (~83 % of Gen3 x16); every pair touching B is limited by its x8 slot (~87 % of Gen3 x8),
which a memory-clock change cannot alter.
