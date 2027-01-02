# Table 2: card 1 is wider, not slower per column

`cd work; nice -n19 python3 mri8.py; nice -n19 python3 cause8.py` reads swarm/log/table2.log, 118K, plain, MOE_STRIDE=2, not STREAM. Subtract the same fitted stamp from each launch so the latest card between exchanges, including its own exchange, sums to the plain **card** time (22327/14544 us), as in mri/export.py. All 40 MoE segments are gated by card 1. See mri8.log, cause8.log.

MEASURED net, 30 chats:                          card0     card1    card2    card1/peer
- Up as labelled in MRI, us                     3296.3    3772.9   3323.1     1.140
- of which mix_late0 (mixer, not expert)         776.6     782.9    791.8     0.998
- of which moe8_quant                            126.3     125.6    125.2     0.999
- actual gate/up, stride_up4+5                  2393.4    2864.4   2406.2     1.194
- actual down excluding final reduce            1958.9    2051.9   1949.4     1.050
- all MoE-side work between the two exchanges   7651.2    8174.2   7671.7     1.067
- exchange after MoE                            1829.9    1301.2   1794.6     0.718

The 463.2 us label gap is 464.6 us gate/up, -1.3 mixer, -0.1 quant. Same 24 Q4K and 16 Q5K layers on every rank. Per layer grid.x = FF/8 = 20/24/20, y=60. Q4K up total groups 28800/34560/28800; Q5K 19200/23040/19200. At 30 the per-group time of card 1 relative to averaged peers is 0.9987 Q4K and 0.9894 Q5K; all 40 per-layer ratios lie in [0.9790,1.0083]. At 16 the aggregate normalized ratio is 0.9818. Router logits run 3.8% faster on card 1 at 30; no evidence of a general slow card. Down has equal grid counts and the same eight-lane reduction, but 6/8 active loading lanes on 1, 5/8 on 0,2; Q5K and Q6K both cost ~5% more on 1. Independent width control, same route table and simulated card, changing only ff (`shards8.sh`, `shards8.py`, d6476e8ccf61, full-grid CPU simulator bit checks both widths): 30 up 2264.7 -> 2648.4 us and down 1781.8 -> 1852.0; 16 up 1373.7 -> 1578.9 and down 1055.5 -> 1109.3. Width alone recreates 454/562 us of the 30-chat up+down gap despite a different route sample; the MEASURED time per column is the stronger evidence. The link isn't in the local weight read. The 511 us exchange difference cancels the 513 us work difference; don't count both.

DERIVED: keeping total work fixed, the gap one can remove by **redistributing** is max minus mean, not max minus min. With perfect fractional work per layer and no transfer cost at 30 it's at most 341.9 us, not 513. At 16 at most 213.1 us. Charging each shifted block the layer-specific observed difference for up + down gives 23.025 -> 22.718 ms at equal fractional width. Moving the 192 block to 0 or 2 gives 23.064 or 23.085 ms, respectively. These are plain step means in the profile run, not medians from the speed arms. The minimum equal fractional width 170.667 is not a valid Q8 block boundary. Repartitioning columns changes the down sum tree (counterexample BALANCE.md). An exact transfer of activations back to card 1 would incur extra PCIe + synchronization; no gain above threshold. Keep 160/192/160.

Classification issue: mri/export.py part() does not recognize mix_late* as mixer. Also mri/compare.py drops out entries when part() returns None. Repro: `python3 classify8.py` (classification.log). A bug event is in work/maintenance/events.jsonl; the shared files are outside lane write scope.
