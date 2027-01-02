# astra3 trials

- order1, 2026-12-26: matched policy diagnosis, no speed credit. Four same-mask arms, ordered/ordered/unordered/unordered, 20 retained samples each; paired median policy difference 34 us, ordered duplicate difference 72.5 us. Unordered is not bit-equal (relL2 5.83e-6). rc=1 explained. Commit 9677f49f. No production kernel change.

- selectcombined-exact1,2026-12-26:rc0,physicalcard0,189/189 exactness PASS.81 combined early/all-keys plus108 two-stage tiled selectors. Synthetic scores only; no timing. Tiled compile25/29VGPR,zero scratch; normal16377/M1 SIMULATED109.153->38.218us kernel sum; same-path1M ESTIMATE440.472us,below speed gate. Source44eeed0f; hashes work/tiled/card-result.json. Runtime unchanged.
