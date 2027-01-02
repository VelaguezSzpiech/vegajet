# FIXES.md: every fix of P1 to P5 in iq1m/clmega and its switch
Switch word: core/ds41_iq1m_switches.hpp, start value VJ_FLOW_OPT (names joined with + or a number), all off by default, may change between two steps.
Forecast = us saved per whole step, one row / six rows. D = DERIVED, E = ESTIMATE, M = MEASURED (whole step). Whole-step evidence of the combined run: TRIALS.md.

| fix | switch | commit (owner) | evidence before the run | forecast @16 | forecast @1200 |
|---|---|---|---|---|---|
| chain over 40 layers, prebuilt lists | always on | 9ac93dcb, 8e886b4b (flow) | whole step 13.75 / 36.90 @16, 17.09 / 43.21 @1200 (M, clstep) | base | base |
| dense products in place, 176 B layout | none, weight layout fixed at load | 22197b16 (attn) | exact PASS @16, 3 repetitions | 100 / 1330 E | same |
| no fences on launches without barrier | nofence | 0243f8e2 (clstep) | hc_mix 738 / 2205 us on the path | 700 / 2100 D | 700 / 2100 D |
| prebuilt arguments in card memory | kavram | 0243f8e2 + 53a06101 (host mapping was missing, never ran) | none | not priced | |
| Engram ahead, DSpark taps in the queue | engram+tap | 0243f8e2 (clstep) | timeline | 670 / 2100 D | same |
| copies beside their neighbours | parcopy | 0243f8e2 (clstep) | launch cost | 350 / 350 D | same |
| kernel code in card memory | codevram | c6d72bac (clmega, idea clstep) | none | not priced | |
| attention objects t3 | csanew (off = object of 26c75802) | 0f32d928 (csa) | card probe | 0 / 429 D | 0 / 429 D |
| one row reads the selection itself | rawsel | 975195e0 (csa) | union 483 us on the path | 0 / 0 | 480 / 0 D |
| union once per selector layer | unioncache | 661c06ae (csa) | 966 us in 38 launches | 0 / 0 | 0 / 750 D |
| one-row gate/up IQ1_S | gu1s | 32ff6974 (experts) | card probe 23 us x 14 | 330 / 0 D | same |
| one-row gate/up Q1_0 | gu1q | b2c6e262 (experts) | card probe | 270 / 530 D | same |
| one-row experts to the one-row kernel at six rows | hybrid | 32ff6974 (experts) | card probe 15 us x 14 | 0 / 210 D | same |
| Q1_0 gate/up parallel over rows | m6z | c9803eab (experts) | none | 0 / 170 E | same |
| one-row head and hash products | head1 | 0fd95254 (clkern) | timeline | 410 / 0 E | same |
| logits of all cards copied at once | headpar | 0fd95254 (clkern) | timeline | with head1 / 1120 E | same |
| router on card 1 | router1 | 1bda105c (flow) | failed parity once, DPP fix not proven on the card | 460 / 360 E | 480 / 360 E |
| router and publish in one launch | routerrow | 1bda105c (flow) | as above | with router1 | |
| IQ1_S sum tables | VJ_IQ_PLANAR=1, per process | b3a94c30, 824e324d (clunlock) | six rows gate/up 228 -> 82, Down 146 -> 77 us (card probe) | 270 / 3800 D | same |

| state kernels: mixing, post_y, prepare | mix, posty, prep | 21578595 (clstate) | host lane emulator with guard pages, bit-equal | 450 / 450 E | same |
| index scorer with four lanes per key | idxfast | b088fc82 (csa), wired into the chain by clmega | 47,243 scores bit-equal on the CPU | 0 / 0 | 271 / 600 D |
| task tables read from host memory | taskdirect | 60ea925c (flow), redone here for the 16 KiB slots | CPU tests | 350 / 350 D (instead of the table part of parcopy) | same |
| host copy of the logits on six threads | with headpar path, always | 7bf8bc88 (clkern) | whole step (clkern) | 0 / 400 E | same |
| REFUTED on one card (257.7 against 250.6 us, clkern), removed: six-row dense in multiples of 60 groups | even (only in r6) | 79836de2 (clkern) | coverage of all rows proven on the CPU | not listed here, see proof dense-m6-balance | |
| router and publish in one launch, all row counts | routerx (r6) | 6e531bda (clstate) | lane emulator, bit-equal | 150 / 550 E | same |
| index weights beside the index query | idxpar (r6, needs nofence) | 840f6e0c (clstate) | lane emulator | 0 / 0 | 100 / 250 E |

Not taken in: xdown Q8 v_dot4 (changes results, owner decision; also dead on the active path). Without a commit so far: csa picks.
Measured baselines are other people's runs; the combined run carries its own baseline arm.
Guards in every sweep: each launch of the first step of an arm is checked (all addresses inside a live buffer that is mapped on that card), first step not timed, every timed step follows a step of the same arm.
| four streams collapsed on card 0, one wait at the end of the step | collapse (r7, bit 22) | 39c4e44a (clstep) | coverage, bounds and bits on the CPU | see clstep/work | |

Not merged yet: flow 4e367a9f (contains the router fix 7595e7d4, the window copy in one piece and the index product), flow c328359a (its own kavram), csa VJ_FLOW_CSA_VRAM_META, csa t3v2 (eb769102), experts e2037d83 (Q1_0 sum tables, fixed at load).
