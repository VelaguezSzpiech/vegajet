# F-01 screen / F-03 proof — offline only

Base `bab54646` M3. `git am -3 F-01-screen.patch F-03-screen-proof.patch` from this patch folder with paths adjusted, commits `f2f6a08e` and `47190ac1`. Do **not** apply A-03/04 in addition. Adapted A-04's interval union; fused lower-bin histogram, one-plane output, independent integer partial dots, separate refine kernel, M1–4. Enabled by `VJ_HY41_SCREEN_ROWS=1` with **first** position >=655360. No new arena buffers. Exact inspection and speed request: `../requests/F-screen.md`. Rollback entire M3, unset switch. ESTIMATE 0.300 ms for M4 at 980K only. No raw speed claim.

From `spf/src` at F-01 (the offline harness and logs are in `spf/work`):

```bash
O=$DEV_BULK/builds/hy41/s1227b/spf; export TMPDIR=$O/tmp BUILD=split2
bash ../work/kernel.sh stripe_index && bash ../work/gate.sh
H=$O/$BUILD/vj_hy41_stripe_index.hsaco
python3 -B tools/hy41_hazard_check.py "$H:vj_hy41_far_screen_rows"
python3 -B ../work/flow.py "$H" vj_hy41_far_refine vj_hy41_far_screen_rows vj_hy41_stripe_scan
bash ../work/test.sh screen_rows && bash ../work/test.sh far_refine
VJ_HY41_DIRECT=4 VJ_HY41_SCREEN_ROWS=1 bash ../work/test.sh direct_plan
VJ_HY41_DIRECT=4 "$O/direct_plan"; VJ_HY41_SCREEN_ROWS=1 "$O/direct_plan"; "$O/direct_plan"
bash ../work/sim.sh build
export DEEP=$O/../spd/live-candidate/mod/vj_hy41_stripe_index.hsaco
bash ../work/sim.sh 980143 4 2
bash ../work/replay.sh split2
```

Use a new BUILD directory to preserve the delivered binaries. `replay.sh` compiles just engine.o and links the existing M3 prompt, grid and **stand-in** objects. For the coordinator's actual executable instead of `replay_all` use (no execution by F):

```bash
b=$DEV_BULK/builds/hy41; z=$O/$BUILD
../../heavy.sh g++ -o "$z/hy41_flash" "$z/engine.o" "$b/s1227b/spd/merge3/obj/prompt.o" "$O/obj/hsaco_gate.o" "$b/prod/obj/"{grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
```

PASS 198 modules, 277569 launch smoke/1816878 generic args/0 outside, JUNK PASS. Screen 53 VGPR 1824 B, refine 64 VGPR 20792 B, 0 spills, >=240 waves. The generic hazard tool ran out of paths on scan; `flow.py` unions pending accesses conservatively over each PC using its instruction decoder. All 3 relevant kernels zero flags. See `cpu.log`, `sim.log`, `DECODE-LONG.md`. Early 66-VGPR refinement discarded. Early paused/timeout simulator runs excluded; all final runs finished without disabling the shared-workstation pause.
