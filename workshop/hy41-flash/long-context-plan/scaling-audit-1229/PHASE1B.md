# Phase 1B · replicated native Q5

## CPU findings

The Phase 1 marked rank 2 interval at epoch 9 includes 4.167 ms attention/gate, 1.958 ms attention/gate with index store, 1.760 ms scan, 1.259 ms merge, 0.637 ms query and 1.053 ms additional index store. The total is 10.83 ms. These are grouped timestamps, so fused labels include multiple operations.

In core/hy41_rows_step.hpp around line 628, independent mode emits one barrier-marked launch per row for linear core, linear QK and far operations except far query. This runs before rows_private, rows_attn and direct scan. It preserves independent positions and cache pointers. The gate survives replication. Simply enabling RMP or removing the branch cannot safely batch arbitrary positions. The 33–272 position history lacks the far path. In mri/1227/passes_all.csv the 8K drafts four-row card 0 attention and index groups (excluding joint Q/K projection) already sum to 9.77 ms. The unmarked full step at positions 7702–8491 was 20.454 ms for a single history. There is no evidence for a 3–5 ms replacement from changing the layout alone.

In tools/hy41/slots/striped.hpp each sparse layer distributes slots 1–3 one per rank, with slot zero replicated. Each rank therefore has 24 local and 24 potentially remote slot-layers. In ops/kernels/vj_hy41_far.hip pools below 512 read local home. The rest read the bound packed address. There are 64 groups × 4 waves × 2 records, each storing four positions. Maximum useful remote read payload is 29,196,288 B Q8 or 19,759,104 B Q5 per rank, equivalent to 4.26 or 2.88 ms at 6.85 GB/s before transaction overhead. Actual peer traffic and effective bandwidth were not measured. The balanced owner count cannot explain rank 0's lower gather time. Rank 0's 28–40 ms subsequent exchange is consistent with waiting for ranks 1 and 2. No attribution to a specific physical link is justified. Option A is excluded.

## Admission

The isolated host retains the existing 30.05 GiB slab setting, rounded up to 30,772 MiB, allowing space within the 30.2 GiB rail for queues and inboxes. It uses the native kFar5 format (1,608 bytes per record) on every home. The slot owner uses four local allocations per rank and skips stripe registration, route validation and publication. Local KV copies, normal barriers and TP3 exchange remain. No kernel changes, new weights or deployment.

The CPU loader model uses real metadata, aligned buffers and a 526,080-byte allowance for the difference between planner and committed counts in both Phase 1 controls. Hardware must match the predicted counts exactly. At 247,552 tokens each, projected free MiB are 202.371, 266.063 and 286.829. The next 128-token increment leaves only 200.2 MiB on rank 0 before the allowance, below 200 MiB after it. This is the maximum projected within the existing slab policy. See phase1b/boundary.txt and phase1b/result.txt.

## Measurement protocol

Use the isolated build in /srv/dev-bulk/builds/hy41/phase1-1229/v3. Apply phase1b/replicated.patch to the earlier v2/source with -p1 from a copy of that source. The build reuses the A1 device objects. The new server launch uses the existing sealed pack supervisor and project card.sh live. Use the same load for joint and serial requests with seven distinct keys per input at 3,072, 65,536 and 247,040 occupied tokens, 512 output allowance. Check token IDs and all three rank words including the reader, plus exact ordered recall separately. Exclude transition and marked steps from the steady rate. Zero publication fences required. Host route timing can include timer overhead even with no routing. No promotion or subsequent kernels. A 25 ms step gives 160 aggregate. 210 aggregate requires 19.048 ms.

## Preflight log

After the workstation restart, GPUQ reported no jobs and closed admission. The dry run and recovery command both refused an empty hold dated 1798580783. The coordinator's release check identified one problem, that the monitor did not write the hold. A separate passive hardware sample found zero UE/DE, 1140 MHz MCLK and HBM temperatures of 43/41/46 °C. These readings were at idle, before the 175 W job cap. The idle reading of 200 W is the configured cap. The launch requires 175 W on all three devices and active guards throughout.

The sealed private manifest is 32e2a4e9affd37bc068ee43a021fd39a32b9167fbe090c31a3fe3b77ff3fd645. The rollback manifest is 0bce1171b63ce2ac4fe5dde56b0a45199650e2bd5be3ceab15af8814e263abcf. The solo symlink remains hy41-brakefix-v3. The CPU artifact check passed against pinned models. No evidence of device speed or retrieval quality follows from admission alone.
