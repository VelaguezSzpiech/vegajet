# Scope of the one-load suite comparison

Only 256-visible cases with a same-target, identical raw replay can enter. The original profiles use the corresponding staged replay only where the complete 640-position teacher trace matches bit for bit. Peak verify rows M and session count N must match. The general shape table comes from the paired Card 0 kernel tests. This suite compares end-to-end speed for requested profiles. It cannot change the user’s precision, adapter choice or model. The raw-covered rows with one eligible profile are evidence of correctness only.

Regime | N | Peak M | Case | Paired speed candidates
---|---:|---:|---|---
swarm | 8 | 14 | swarm:prose_8_8160 | max
swarm | 8 | 15 | swarm:code_8_249984 | max
swarm | 8 | 15 | swarm:code_8_8160 | max
swarm | 8 | 15 | swarm:edit_8_8160 | max
swarm | 8 | 15 | swarm:prose_8_249984 | max
swarm | 8 | 30 | swarm:edit_8_249984 | max
swarm | 10 | 15 | swarm:prose_10_249984 | base, max, q8, turbo
swarm | 10 | 15 | swarm:prose_10_8160 | base, max, q8, turbo
swarm | 10 | 18 | swarm:code_10_249984 | max
swarm | 10 | 18 | swarm:code_10_8160 | max
swarm | 10 | 20 | swarm:edit_10_8160 | max
swarm | 10 | 30 | swarm:edit_10_249984 | max
