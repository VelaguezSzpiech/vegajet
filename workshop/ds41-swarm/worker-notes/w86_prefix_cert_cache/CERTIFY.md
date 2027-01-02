# certify_mtp_and_caching: PASS

arena 30.2 GiB/rank (cap 30.2)

| check | result | detail |
|---|---|---|
| cache arena <= 30.2 GiB in /proc/90016/environ | PASS | VEGAJET_VRAM_ARENA_GIB=30.2 |
| CACHE TURN_A_COLD VmSwap == 0 | PASS | 0 kB |
| CACHE TURN_B_PARTIAL_HIT VmSwap == 0 | PASS | 0 kB |
| CACHE TURN_A_FULL_HIT VmSwap == 0 | PASS | 0 kB |
| TURN_A_COLD prompt > 384 tokens | PASS | 453 |
| TURN_A_COLD was a miss | PASS |  |
| TURN_B_PARTIAL_HIT hit the cache | PASS | {"matched": 384, "restored": 384, "writes": 54, "flags": "DSpark window seeded"} |
| TURN_A_FULL_HIT hit the cache | PASS | {"matched": 384, "restored": 384, "writes": 54, "flags": "DSpark window seeded"} |
| TURN_A_COLD == TURN_A_FULL_HIT | PASS | 5e83ae9807132a9b549d7c5eea8a4e15fa8259bb5f1bb182ab9dc2990bf9dd5c vs 5e83ae9807132a9b549d7c5eea8a4e15fa8259bb5f1bb182ab9dc2990bf9dd5c |
| TURN_B_PARTIAL_HIT rank0 restore@384 == cold capture@384 | PASS |  |
| TURN_B_PARTIAL_HIT rank1 restore@384 == cold capture@384 | PASS |  |
| TURN_B_PARTIAL_HIT rank2 restore@384 == cold capture@384 | PASS |  |
| TURN_A_FULL_HIT rank0 restore@384 == cold capture@384 | PASS |  |
| TURN_A_FULL_HIT rank1 restore@384 == cold capture@384 | PASS |  |
| TURN_A_FULL_HIT rank2 restore@384 == cold capture@384 | PASS |  |
| TURN_B_PARTIAL_HIT MTP verify ran from the restored state | PASS | verified=45 accepted=18 mean_accept=0.40 |
| TURN_A_FULL_HIT MTP verify ran from the restored state | PASS | verified=31 accepted=33 mean_accept=1.06 |
