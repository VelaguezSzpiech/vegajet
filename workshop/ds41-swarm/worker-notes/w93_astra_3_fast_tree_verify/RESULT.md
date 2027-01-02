# M6 Top-2 tree verify — offline result (821b8a4)

**CPU parity PASS.** In the 40-layer DSpark mock, the same fast flags reduced the M6 tree table from 2,009 to 1,549 packets (−460, 22.9%). Full-template hits went from 0/59 to 56/59. This is a mixed VM/standalone sizing fixture, not the live 938-packet plan. Neither 640 packets, 23 ms nor throughput was established on silicon.

## Patch

`lane.patch` changes `core/vm_engine.cpp`, `core/ds41_dispatch_hot.{cpp,hpp}`, and `tests/test_ds41_dspark_e2e.cpp`. No device code, symbol or gate-table changes. `core/ds41_verify_tree.hpp` already derives the correct Top2M6 ancestry and acceptance path.

- Use the existing linear feature flags and guards for micro-batching, MoE prep/router/HC/GU folds, compact seed, HOST_FAST, HOST_ZERO, ZERO_HOST and template replay. No new defaults. The wo_b + AR v6 matcher was already enabled for trees; unrelated dense packets must not be deleted. No change to its operand checks.
- Both full and per-run cache keys include exact ancestry (`0x2b150b050301` vs linear zero). Full hits bypass cold planning. On misses, plan stateless operations before installing tree twins. Keep linear attention, linear idx, positional macro chain, compact linear seed RoPE/ring and linear warm Engram out of tree passes.
- Replay scalar positions by logical depth, not physical row. Rebase branch seed-ring pointers every replay so the writer’s slot addition still lands in that physical row’s branch scratch, including across wrap. Preserve the existing tree RoPE/CSA/reduce and indexer prefix ABIs, Engram prefetch and winning-path commit.

## Evidence

Only CPU mock/emulation binaries were executed. Compiled modified host translation units with clang++ C++17 and linked offline against local copies of the 821b8a4 static archives; no full build or device run.

- `bash fast.sh` (`tmp/fast3.log`), default `--tree` (`tmp/default.log`), and HOST_FAST run-only cache (`tmp/run_cache.log`): **150/150 tokens identical, linear == tree == oracle** in each. 59 tree passes, 20 branch-B wins, 49 commits, no fallback or tree undo. Test checks replayed positions, ancestry, ring destinations across wrap and tree/linear cache separation. `tmp/baseline.log` uses original test/archives with the fast flags. The mock supplies oracle predictions, not real GPU numerical results; this fixture has no active idx or raw Engram.
- Additional standalone policy probe `tmp/q8.cpp` / `tmp/q8.log` selected Q8Wave64 instead of the fixture’s Q8Ffn. Each of three cached tree tables contained **one** `vj_dspark_tile_q8_wave` main projection with `m=6` (5120 × 15360), same 150-token parity.
- `test_ds41_verify_tree_cpu` (`tmp/tree.log`): 111 steps, **254/254 emitted tokens and logit rows bit-exact**, 111 live-state checks, 112 linear split-KV vs scalar checks. Corrupting the branch-B ancestor mask changed logits as expected.
- `tmp/checks.log`: tree host, compact seed, MOE_PREP (48 cases / 256 tokens), HOST_ZERO, ZERO_HOST engine fixture and wo_b AR v6 (50 TP3 replays) passed. These test individual arithmetic/scheduling paths; the mock does not prove a specific live MoE fold count.
- `git diff --check`, `git apply --cached --check lane.patch` against 821b8a4, `git -C /srv/dev-bulk/vj-ds41-swarm/repo apply --check "$PWD/lane.patch"`, and `bash tools/privacy_audit.sh` passed.

## Offline gfx906 artifacts

`bash build.sh` uses TheRock hipcc `--genco --offload-arch=gfx906`, unbundles the ELF, then invokes the requested repository strict gate `--max-vgpr 40` per object. `hsaco/` contains five **unchanged-source** verification builds, not a replacement runtime bundle. `gate.log`: 16 symbols pass, max 40 VGPR / 10,368 B LDS, zero scratch, FLAT and BFE64. `size -A` maximum aggregate `.text` 14,212 B. Hashes in `SHA256SUMS`.

An exploratory build of the pre-existing optional long-context tree-select twin passed the script but used **19,488 B LDS**, above the mission's stricter 16 KiB limit. It is not included or modified; the existing runtime select binding/eligibility remains unchanged. No new kernels are required for deployment.
