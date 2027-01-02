# RCCL build — dropped, with the evidence (session 1ba150, 2026-11-15)

**Decision: DROP the RCCL build.** Do not spend a GPU window on RCCL or on a tensor-split benchmark to justify
it. The written justification the goal asked for is below.

## 1. The build tree is not buildable as inherited

The handoff said `build-rccl` was "[quote removed]" and
that `make -j4 llama-server` would produce one. That is wrong. A dry run shows the tree cannot link:

```
$ cd $HOME/src/llamacpp-gfx906-furnace/build-rccl && make -n llama-server
make[3]: *** No rule to make target 'bin/libggml-hip.so.0.24.0', needed by 'bin/libggml.so.0.24.0'.  Stop.
make[2]: *** [CMakeFiles/Makefile2:2012: ggml/src/CMakeFiles/ggml.dir/all] Error 2
make[1]: *** [CMakeFiles/Makefile2:5408: tools/server/CMakeFiles/llama-server.dir/rule] Error 2
make: *** [Makefile:1947: llama-server] Error 2
```

`GGML_HIP=ON` and `GGML_HIP_RCCL=ON` are present in `CMakeCache.txt`, but no rule generates the HIP backend
library the link needs, so the generation is stale or incomplete. This is a full reconfigure-and-rebuild, not
the short incremental the handoff assumed. Anyone who wants it should start from a clean configure, not from
this directory.

## 2. Even a working build cannot pay for itself on this box

- The MI50 host links are **Gen3 and asymmetric**: `<pci-45>` sits behind a Gen3 **x8** root port
  (~7.88 GB/s), `<pci-48>` behind Gen3 **x16** (~15.76 GB/s). Measured live 2026-11-15.
- Allreduce at the x8 bottleneck is **~1.4% of a decode step per token** at ~46 t/s. That is the ceiling on
  what any collective can recover, and RCCL does not reduce the bytes moved.
- Tensor split additionally gives up the IQ repack path that makes mode 1 the fastest kernel here
  (`results/runs/20261114T2028Z-9de4c4-ornith-iq-moe-ab`), and it measured 41.11 t/s (d4096) vs 40.26 layer
  split with far higher variance (tg128 36.56 ± 12.37).
- Layer split is also what the production profile uses (`ORNITH_SPLIT=layer`).

## 3. The direct layer-vs-tensor number is being produced by the session that needs it

37e5de ran its own split A/B on Qwen3.8-27B: arm 1 single-GPU 23.9-24.1 t/s decode (5 reps, 21.75 GB on one
card), tensor arm ~5.5 t/s, runs `20261115T0145Z-37e5de-qwen-split-ab` and
`20261115T0200Z-37e5de-qwen-split-ab2`. It confirmed the Gen3 x8 root port gating every host-staged allreduce
is consistent with that ~4x gap at the mechanism level, and said the RCCL build "remains useful for the
layer-vs-TP comparison on Flint (which is next) but not needed to explain the Qwen tensor collapse."

So the question RCCL was meant to answer is already answered for the model that motivated it, by a run that
exists. Re-measuring it here would duplicate another session's work.

## What would change this decision

- Flint reaching a gfx906 build and needing a layer-vs-tensor comparison where the collective is a larger share
  of the step than 1.4%.
- A measured allreduce share materially above 1.4%/token, e.g. after a link change or a different split.
- A clean `build-rccl` configure that actually emits `bin/libggml-hip.so`.

Until one of those happens, RCCL stays dropped and no GPU window is spent on it.
