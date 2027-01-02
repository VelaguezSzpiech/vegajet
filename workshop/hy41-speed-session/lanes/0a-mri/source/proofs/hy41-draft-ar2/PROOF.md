# Whole draft step: wave-split exchange ar2 (loads first, send afterwards)

Current best whole10 MEASURED: tail3 3255.4 us short / 3975.5 us long; ar total 496.8/519.2 us (13 launches:
10 big layer sums + 3 small lc sums). Chain table (NOTES/work CHAIN.md): 127 real launches, longest
dependent chain 3117.0 us short / 3808.8 us long; independent branch slack only 195.5 us long, host wall
excess ~230 us.

ar2 (ops/kernels/vj_hy41_draft_ex.hip): block 256 = waves0,1 senders and waves2,3 receivers, 128 cells per
WG (grid doubled, launch count unchanged). Sender loads own values then stores both peers and issues no loads
after. Receiver issues no peer stores; it loads own values and spins on peer cells (same 5e6 tick 0.2 s
limit), writes fixed card-order sum. CPU emulator bit-exact/packs/failure paths PASS; gate VGPR19 SGPR38
0 scratch LDS0. Forecast: 3976 -> 3729 us (19 us x13). Refuted if <200 us faster at pos2048 or verify fails.

RESULT whole11 (05:32 MEASURED, cards/whole11.log): cur 4610.4/5483.4; best6+tail3 3263.3/3966.0; tail3+ar2 3283.3/4002.3.
ar2 REFUTED (+20 short / +36 long; forecast 247 saved). Wave split doubles grid/waves and receiver spin shares WG resources; PCIe transfer/peer skew dominates, not store-load order. Verifier --slots 3 PASS both arms tail3 hidden1.222e-6/2.034e-6 conf <=4.089e-7/1.685e-7.
