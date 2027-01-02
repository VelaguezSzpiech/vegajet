# NOTES clrace5

## State at the reset by the user, 2026-12-25 (race over, card run ends1-ex16 cancelled before it started)
Branch iq1m/clrace5, staging f64b517d merged (59239da2). Build work/b/r3, kernels work/mod/m2, card script work/ends1.sh (never ran on the cards).
Switches, off by default, one row only: 49 dnpub (Down publishes itself), 50 waitcopy (wait launch copies y), 51 listwait (group beside the shared Down copies the task list). Mask with base: 0xe00005f597ffe.
MEASURED ON THE CARDS: nothing of this work. No exactness run, no speed run.
CPU checks: 12 step tests x 4 masks rc=0 on the merged build, --dry fits at 16 and 1,200; new kernels bit-equal in simulator 3d90b9a1ce3b on layers 7 (IQ1_S) and 11 (IQ1_M). Layer 10 (IQ2_XS) was bit-equal only before the last change of wait_copy. test_iq_state_m6 PASS before the merge only.
Not covered by the CPU tests: epoch release in the real backend (read, not run); wait_copy reads y about 0.3 us after the flag.
DERIVED (dependency graph of mega15e, not measured): three folds -444 us per step (gate leaves 386); every pair of the half fused at 2.6 us per boundary -737 in total. Below 1 ms.
Next structures: routed launches queued early at most -73 more. Shared Down + routed gate/up in one launch 66 to 175 more. Routed gate/up as one group per unit: 20.41 against 19.53 us simulated, bit-equal.
