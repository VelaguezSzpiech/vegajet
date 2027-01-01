# Tests of one model without loading it again
## A. Several positions and arms after one load
Already in iq1m/clmega (09066082): `--verify-sweep ... 16,1200` and VJ_IQ_SWEEP_OPTS; merged by clstep, clstate, clkern. Not built twice.
iq1m/clload adds one fix: window counters of the exact check are cleared per position (FROM THE CODE: 1200 after 16 fails falsely without it).
Not reusable in one process: another binary, kernel folder, placement or card limit.
## B. Holder process (PROOF ONLY, nothing of the engine built)
Runtime calls: Device::export_dmabuf / import_dmabuf (core/kfd_runtime.cpp). Proof: tools/vj_holder_probe.cpp, build work/hold/mk.sh.
FROM THE DRIVER SOURCE (v7.0 amdgpu_amdkfd_gpuvm.c, import_obj_create): imports are always WRITABLE and EXECUTABLE. A read-only
mapping does not exist, so a faulty test can damage the shared weights: hashing between tests is mandatory, not optional.
### Design, if it is built
- Shared: only the routed experts on the cards (29.19 GB per card with S302) and later the experts in RAM. Written parts (dense, slots, KV, scratch) stay in each test's own arena.
- RamImage puts [dense | hot | slots | KV] into one slab. The hot range needs its own 512 MiB buffers in the holder, imported at consecutive addresses; bind() takes that base instead of base+hot.
- Key: SHA of VERIFIED, placement file, card limit, blob layout version, VJ_IQ_PLANAR and every later change of blob bytes at load. A different key loads normally. Load and layout tests opt out by a switch.
- The holder starts and ends inside one gpuq job of at most 10 minutes. It checks sums of all pieces before every hand-out; mismatch, crashed test or heat stop ends it. It dies with its parent (PR_SET_PDEATHSIG).
### Numbers
(pending)
