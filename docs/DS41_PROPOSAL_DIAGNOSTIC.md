# DS4.1 chained verify seed (off by default)

`VJ_DS41_GPU_KAPATCH=1` opts into a KFD handoff from the five-slot DSpark proposal to the **first real verify dispatch**, not a device-only decode loop. Rebuild `vj_ds41_kapatch.hsaco` with its four-symbol kernarg map. The supported route needs `VJ_DS41_VERIFY_ZERO_HOST=1`, a live cached BF16 seed on every rank, and a mapped embedding file. A device-owned read-only copy of that table uses up to 2 GiB of pinned host memory shared by all ranks. Missing bindings, unsupported widths, sampling, trees, smart/depth policies and other unsupported draft transforms keep the host path.

Each rank stages the proposal, gate, retirement dispatch, token-indexed BF16 verify seed and completion barrier in one group. There is one doorbell per rank and no host wait or proposal transfer between the proposal and seed. The seed header is excluded from host publication. The gate checks cumulative survival, bounds and the anchor. On the exact cached width it writes tokens, patches the typed seed arguments and releases the header. On mismatch it writes only a noop KD to the packet. A separate barrier dispatch then releases the **noop** header: leaving an invalid slot forever would block completion.

The seed widens the requested BF16 rows into the ordinary batch x/res/hc/premix images. These are speculative scratch only. After all ranks drain, the host checks sticky errors, consumed epochs, masks, all token prefixes, and the original host policy (including floating-point threshold boundaries). `step_batch` skips exactly the seed upload and dispatch once, only for matching live arguments. Otherwise the normal host seed overwrites any speculative rows. Engram preparation, remaining verify packets, acceptance and rollback remain host-coordinated. A transport failure is not a semantic miss: do not retry an uncertain submission.

`VJ_DS41_ASYNC_CPU_SPEC=1` independently enables speculative Engram planning when cascade and linear batched verification can consume it. Streamer-only fallback does not start the worker; ticket availability is checked separately before warming.

Offline test from repository root:

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -I. -Icore -Iinclude tests/test_ds41_kapatch_contract.cpp -o test_kapatch
VJ_DS41_GPU_KAPATCH=0 ./test_kapatch
VJ_DS41_GPU_KAPATCH=1 VJ_DS41_ASYNC_CPU_SPEC=1 ./test_kapatch
```

This models TP3 ring publication and executes HIP bodies on CPU. It cannot certify GPU ordering, I/O, performance or token parity on silicon.
