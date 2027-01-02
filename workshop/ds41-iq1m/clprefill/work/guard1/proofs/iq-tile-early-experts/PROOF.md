# Experts of the prompt tile start earlier
In joint23.tsv (1,200 tokens) every layer loses time at the start of the experts, on the last card to be ready:
1. the push of x to the other cards runs alone, then the own shared expert (one barrier for both);
2. after that the cards are empty until the host has written its tables; the tables need neither the cards nor their results.
Change: push beside gate/up of the own shared expert; tables before the wait; the shared expert of the other rows is sent before
the first group is built. Same launches with the same arguments, no new kernel, no other order inside any sum.
Replay of the 40 traced layers (work/start_replay.py): start 331 -> 279 ms with 1., -> 245 ms with 2. as well.
Claimed on the path of the prompt (us per six input tokens): 45 of 52 ms on block copy, since push and gate/up share card memory,
and 29 of 34 ms on block host experts, which is what the traced path holds.
CPU: work/scr/early-bounds.log, all addresses, one signal, slots freed only when nothing unsent waits for them.
Refuted: any difference in window, compressed state, routes, picks or last logits, or less than 1 percent of the whole prompt.
