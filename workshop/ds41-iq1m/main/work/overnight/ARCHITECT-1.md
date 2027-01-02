# ARCHITECT-1: experts and serial small kernels, one row, 1,200 tokens (25 December)
**Result: no lossless design found reaches 1 ms.** Build none. The best is about -0.44 ms before its cost in misses.

Source: mega15e-trace arm 3, 6 steps, critical-path graph (clattn/work/dagbase.py). Base 10,731 us, 177 below the MEASURED 10,908. Launch times are MEASURED; every saving is DERIVED by changing those times or dependencies. No simulator.

## Ceilings
| change | us per step |
|---|---|
| every launch starts as soon as its data is ready, no queue order | -501 |
| all routed gate/up AND Down take half the time | -998 |
| routed Down 20.8 -> 12.1 us (Q1_0 gate/up time per weight) | -403 |
| IQ1_S gate/up 38.6-42 -> 21.2 us (Q1_0 time), 14 layers | -254 |
| the last two rows together | -657 |
| post_y and state_prepare at 4.5 us each (a copy launch takes 3.8) | -509 |
| 2.4 us less at EVERY launch end on every card | -1,705 |

"Routed experts 2.29 ms" contains the output head (291 us), so experts proper are about 2.0 ms.
Only the last row exceeds 1 ms. It needs whole layers in resident launches, and the card contradicts it: 2.4 us per boundary was MEASURED only for O_A+O_B; shared gate/up+Down got 1.1 us slower; with r64 the O_A+O_B pair saved nothing (40.5 against 40.3).

## Designs examined, by saving per risk
### 1. State on every card, q_a+KV rows in three: -322 (third takes 11 us) to -440 (8 us)
- Parallel: q_a+KV rows; cards 1 and 2 today wait about 40 us per layer. Gone: the y copy and the push of y.
- Allowed because: post is the same program on the same inputs on each card; each q_a/KV row is its own sum. Bit-equal, order of sums unchanged.
- Order per card: wait, post, own third of q_a+KV, exchange, prepare, q_b, attention, O_A, O_B, exchange, post, FFN.
- Per layer: mixpair_qa 21.3 -> 11 + 3.75 publish + 1.3 flag; second post 10.9 -> 7.5; peer publish +2 (assumed).
- Against it: about 130 experts lose their place (clmega: loses with drafts on prose). Not in the number. Already in DEAD_ENDS (-0.4 to -0.6); no new reason to reopen it.
- Quickest test: one card, q_a+KV with 600 of 1,792 rows plus publish, 41 alternating pairs against mixpair_qa. Above 8 us + 5 us: drop.
- Files: ds41_iq1m_flow_m6.hpp (attention front), ds41_iq1m_kfd_backend.cpp (flow_m6_chain_to_router), ds41_iq1m_loader.cpp (row split).

### 2. Shared expert beside the routed experts, card makes the task list: -888 at best, about -34 expected
- Today the shared expert (23 us) hides the way router -> host -> launch (about 16 us). Moving it to a second queue helps only if the card picks the six experts itself (+5 us, ESTIMATE); without that -258.
- Data allows it: shared and routed both need only y; the shared result needs its own buffer, added in today's order.
- Saving by share of the shared work that still slows the routed launch: 0 % -888, 50 % -480, 100 % -34.
- Why 100 % is likely: local memory is full. Per unit: Q1_0 gate/up 2 x 32,768 B, Down 1 x 65,536 B, IQ1_S gate/up 3 x 20,544 = 61,632 B of 65,536. A shared group needs 4,096 B, more than the 3,904 B left. The groups can only take turns. (Even spread over 60 units assumed.)
- ovl1 MEASURED for router and gate/up: two queues 25.87 against 26.68 us.
- Further risk: sqrt(softplus) on the card must match the host's bits, or chosen experts change; layers with RAM misses still need the host.
- Quickest test: clmega/work/ovl/ovl.cpp with routed gate/up (both types) and Down in queue 1, shared gate/up and Down in queue 2. Continue only if the routed time grows by less than 25 % of the shared work.
- Files: ds41_iq1m_m6_step.hpp (routed launches), ds41_iq1m_kfd_backend.cpp (routed submission), kfd_runtime.cpp (aux queue), a new router kernel.

### 3. post_y, mixpair_qa, state_prepare in one resident launch: about -190
- Two boundaries x 2.4 us x 40 layers. Not worth a test.

Designs 1 and 2 both change ds41_iq1m_kfd_backend.cpp: two workers could not build them side by side.

## Together
1 + 2 at 50 %: -823. 1 (8 us) + both expert kernel targets: -1,106; adding post_y/prepare at 4.5 us: -1,353. Nobody has reached these targets.

## Where a millisecond is
In the Q5_K products, if p8 is used beyond attention. Body = time above 3.1 us per launch:
| Q5_K body time | attention only | + shared Down/gate/up, head | + both mixpairs |
|---|---|---|---|
| x 0.8 | -394 | -559 | -709 |
| x 0.6 | -787 | -1,099 | -1,393 |

x 0.6 is a what-if, not a forecast; the trace already contains r64 in attention, so p8 may gain less there. The p8 card test decides: `cldense/work/p8card.sh p8-card1` covers q_b, O_A, O_B. Add the shared gate/up, shared Down and head shapes to that run.

**6.67 ms:** all targets above together (experts, small kernels, core 20 us, head 200 us, state on all cards) plus Q5_K launches x 0.6 give 7.75 ms (DERIVED). I see no lossless way to 6.67 ms with these files. By TRACK.md that means giving the user the reversible weight and precision options.
