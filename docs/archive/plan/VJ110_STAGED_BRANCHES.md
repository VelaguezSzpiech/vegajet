<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# VJ-110 staged-branch disposition

> Historical snapshot; see [AGENTS.md](../../../AGENTS.md) for current guidance.

## Audit boundary

Audited **21 local staged refs**, including every local `v12/*` and the
`backup/v13-tree-gpu-clean` row in `TECH_PHASE_C.md`. The immutable comparison
snapshot is `74d343c3c9434bbe5edb3500180e06f4523f9e51` (the `p/vj110` starting tree on the sprint line).
The live integration branch advances independently while other lanes merge.
No ancestral relationship is inferred from patch similarity: these branches often
predate the squashed `8bb0901` release and `3362577` relicensing, so a nonempty
`sprint/v0.2-base..<branch>` log does **not** by itself imply unmerged functionality.

For **each** ref, the audit ran `git log --oneline sprint/v0.2-base..<branch>`,
`git diff --stat sprint/v0.2-base <branch>`, `git cherry sprint/v0.2-base <branch>`,
and scoped full diffs of files changed from the merge base to that branch.
The inventories below pin the comparison to the immutable snapshot for repeatability:

```sh
base=74d343c3c9434bbe5edb3500180e06f4523f9e51
git log --oneline "$base..<branch>"
git diff "$base" <branch> -- <path>
git diff --shortstat "$base" <branch>
```

“Already merged” below means verified content, **not** commit ancestry.
“Superseded” may mean the architectural replacement direction required by VJ-110;
it does **not** certify equivalent GPU behavior or that a historical safety fix is
unnecessary. Especially for runtime/server fixes, a future owner-directed safety
audit must port missing safeguards in the current owning lane, not restore old code.
The full-tree diff naturally includes deletion of later sprint-only files when viewed
in the staged direction; none of those deletions are imported.

## Classification

The commits column names the tip and total commits in the pinned log; the complete
commit list for each branch is below. Ancestor work is classified once and reused.

| Branch | Commits (tip; count) | Decision | Reason | Evidence |
|---|---|---|---|---|
| `backup/v13-tree-gpu-clean` | `df10648`; 71 | Mergeable host sidecar; duplicate executor superseded | Backup contains alternate-history equivalents f53abfa/dda99ca/028cdff/323e8ed/df10648 of the tree-GPU series. Same inherited host plan is selected once, not another executor. | 7307031 core/spec_tree.*; compare backup tree with v13/tree-gpu; current tree-WY sidecar and IR path |
| `feat/v1.3-tpn` | `ee339eb`; 76 | Mergeable sidecars; remainder superseded | Take 9797017 FP/DFlash, 85cb6b7 host-Q4 codec and ee339eb universal DOT8 helpers only. Do not replay M1–M5 Ornith TP orchestration or the alternative expert pack/stream stack. | ir/; core/kfd_device.hpp; core/autopack/; core/row_source.cpp; core/offload/; core/vram_planner.*; selected imports below |
| `v12/asym-experts` | `c271038`; 3 | Superseded by sprint/IR placement | c271038 changes the frozen engine, old sharder/repacker and MoE kernel together; no stand-alone implementation is selected. This is architectural supersession, not a claim of equivalent GPU execution. | core/autopack/placement.*; planner/; core/sharder.*; ir/; docs/CONTRACTS.md |
| `v12/barrier-iq2s` | `35a0e50`; 3 | Superseded by sprint/IR kernel path | d574a79/35a0e50 are optional persistent-super barrier/IQ2 register variants with engine dispatch. They are not independent reference utilities; leave the frozen numerical path unchanged. | ops/kernels/vj_ornith_super.hip; core/q4_dot8_repack.*; ops/kernels/vj_sub4_dot8.hip; ir/ |
| `v12/correctness` | `3529574`; 4 | Superseded as an integration patch; safety audit remains separate | 020bc15/1d851d8/3529574 target old super mailboxes, engine embedding bounds and bench exits. Do not replay onto the frozen oracle. Not asserting that every historical safety fix is present. | current core/kfd_runtime.* and core/kfd_device.hpp; tests/test_kfd_cabi.c; tools/token_compare.py; TECH_UNIVERSAL_IR.md §5.1 |
| `v12/fixes` | `6213d96`; 34 | Mixed: already integrated concepts / superseded / selected host plan | Old toggle-specific fixes must not restore removed persistent paths. Inherited tree plan is selected once; current release and sprint handle their own module lifetime and runtime surfaces. | 8bb0901 release; 1fc57f8 device/engine separation; d624bb1 device ABI; core/spec_tree.* |
| `v12/fixes2` | `efba961`; 39 | Superseded by current loader/IR/runtime path | Adds old expert geometry, epoch draining, fused verify timeout and asymmetric-MTP exclusions to v12/fixes. No wholesale loader or oracle rollback; inherited host tree utility is selected once. | models/ornith/ornith_loader.cpp; core/weight_loader.*; core/kfd_device.hpp; core/autopack/placement.*; ir/ |
| `v12/gdn-recur` | `5c4a379`; 16 | Superseded by sprint GDN/IR path | 5c4a379 introduces a toggle-specific M=1 column-thread kernel plus oracle dispatch. Keep current recurrent and tree-WY implementations; inherited serving changes are not a new sidecar. | ops/kernels/vj_ornith_attn.hip; core/gdn_treewy_engine.*; ir/; models/ornith/ornith_gpu.cpp freeze |
| `v12/m2m6` | `3174da4`; 68 | Already merged content; inherited differences superseded/selected elsewhere | 3174da4 measured-cost speculative policy and token_compare content are in the release tree (license-only deltas); do not replay ancestor kernel/runtime series. | core/spec_policy.cpp and tools/token_compare.py compare equal after removing SPDX line; 8bb0901 release |
| `v12/parser-fixes` | `abf1976`; 31 | Already merged parser content; later sprint changes retained | Chat-template depth/iteration protections compare equal except license; current tokenizer/loader have later differences, so do not roll those back. Inherited old engine branches are handled separately. | core/chat_template.cpp SPDX-only diff; core/tokenizer.cpp and models/ornith/ornith_loader.cpp scoped diffs; 8bb0901 release |
| `v12/runtime-fixes` | `f45e690`; 53 | Superseded by sprint device surface; not a safety-equivalence verdict | RT fixes patch a different KFD ownership/queue implementation and selected-device scheme; wholesale replay would undo current device extraction and ABI work. No new standalone production runtime is imported. | 1fc57f8; d624bb1; core/kfd_runtime.*; core/kfd_device.hpp; tests/test_kfd_cabi.c |
| `v12/serve` | `665db5e`; 4 | Superseded by sprint serving/API work | ee61adf/d5f962d/665db5e alter engine interface and server flow, not an isolated sidecar. Retain the current auth, async/server and API/IR boundaries. | 5dfc06e; core/server.*; core/api_auth.hpp; tests/test_infra_http_auth.py; docs/CONTRACTS.md |
| `v12/server-fixes` | `ac15929`; 43 | Superseded as a whole-server patch; audit items retained | Reliability/cancellation/admission/security patches target the old server adapter and JSON API. Do not replace current server or claim all edge cases are proven. Owner may port individual missing fixes through the serving lane. | core/server.cpp scoped diff; core/json_lite.hpp; core/api_auth.hpp; tests/test_server_sse.cpp; sprint infra/API work |
| `v12/spec-ctrl` | `abc3d08`; 3 | Superseded by released policy and IR execution | 4eba39e older governor is superseded by 3174da4 content already in core/spec_policy.cpp. abc3d08 batched MTP catch-up modifies the frozen executor and cannot be selected as a CPU sidecar. | v12/m2m6 policy content equality; core/spec_policy.*; ir/; oracle freeze |
| `v12/tree-verify` | `7307031`; 3 | Mergeable behind default-off flag | Select only 7307031 core/spec_tree.* and CPU tests. Remove the test of legacy-engine env admission because that engine change is deliberately not imported. | VEGAJET_VJ110_TREE_PLAN; vj110_spec_tree; original models/ornith/ornith_gpu.cpp excluded |
| `v12/verify` | `c23bc4f`; 4 | Superseded by sprint/IR verify path | e6c7c74/c23bc4f pair narrow GEMV and fused norm/quant kernels with old engine dispatch. They are not model-independent sidecars; do not resurrect that verifier. | ops/kernels/vj_spec_gdn.hip; core/gdn_treewy_engine.*; ir/; TECH_UNIVERSAL_IR.md |
| `v12/vocab-gemv` | `6eb20ca`; 3 | Superseded by sprint/IR lowering | 7e4df62/6eb20ca are old ILP-vocab and persistent work-stealing GEMV variants tied to the legacy dispatch; no hand refactor of that path. | ops/kernels/vj_ornith_vocab.hip; ops/kernels/vj_ornith_gemm.hip; ir/; oracle freeze |
| `v13/dot8-planner` | `fdd7bc1`; 71 | Mergeable sidecar; planner superseded | fdd7bc1 is the ee339eb universal-repacker work; preserve its CPU layout/swizzle oracle in a separate unit. 62d5cdf/bb0c215 promotion wiring loses to current planner/AutoPack; no production XOR GPU route enabled. | core/staged_dot8.*; tests/test_v13_dot8_universal.cpp; core/vram_planner.*; core/autopack/placement.* |
| `v13/oracles-offload` | `9d26367`; 70 | Mergeable sidecars; offload superseded | cbe323b/9797017 numerical references and 9d26367/85cb6b7 host-Q4 codec are independent CPU references. The alternate expert_pack/expert_stream and PLE integration are not imported. | core/fp_oracles.*; core/dflash_step_ref.*; core/host_q4.*; core/offload/; core/row_source.*; core/autopack/ |
| `v13/placement` | `a570b85`; 78 | Mergeable sidecar; placement/runtime superseded | a2a49b8 rank timing aggregator remains useful on synthetic timestamp streams. Do not import its model-specific placement schema, bench-scorecard edits, engine admission or GPU dispatch. Reuse ancestor imports once. | core/rank_timing.*; core/autopack/placement.* (2e92f8e); docs/CONTRACTS.md rev 2; ir/ |
| `v13/tree-gpu` | `e55f24d`; 71 | Mergeable host sidecar; executor superseded by IR direction | Take inherited 7307031 CPU ancestor mask/accept/commit plan only. c905be9/e966e86/955a18e/494a12f/e55f24d modify old two-rank kernel/executor/KV/drafter paths and are not an isolated sidecar. | core/spec_tree.*; core/gdn_treewy_engine.*; models/ornith/ornith_treewy.*; ir/; TECH_UNIVERSAL_IR.md §5.1 |

## Selected path-limited imports

No whole staged commit is safe to replay: even reference-only commits include the
shared top-level build list, and some selected commits bundle forbidden oracle edits.
These are **path-limited cherry-picks** of source/test blobs, not branch merges and
not claims that the complete original commits are now ancestors. Source commit IDs
are retained here and in the integration commit. No old CMake, engine, runtime,
header contract, kernel, model-loader, or CLI edits are selected.

| Origin | Selected content | Default-off CMake option | CPU ctests |
|---|---|---|---|
| `9797017` (= `cbe323b` reference content) | `core/fp_oracles.*`, `core/dflash_step_ref.*`, corresponding tests, `tools/dflash_hidden_diff.cpp` | `VEGAJET_VJ110_FP_ORACLES` | `vj110_fp_oracles`, `vj110_dflash_step_ref`, `vj110_dflash_hidden_diff` |
| `85cb6b7` (= `9d26367` codec content) | `core/host_q4.*`, codec-only `tests/test_host_q4.cpp` | `VEGAJET_VJ110_HOST_Q4` | `vj110_host_q4` |
| `7307031` | `core/spec_tree.*`, host-plan-only `tests/test_spec_tree.cpp` | `VEGAJET_VJ110_TREE_PLAN` | `vj110_spec_tree` |
| `a2a49b8` | `core/rank_timing.*`, aggregator-only `tests/test_rank_timing.cpp` | `VEGAJET_VJ110_RANK_TIMING` | `vj110_rank_timing` |
| `ee339eb` (= `fdd7bc1` universal helper content) | additive universal layout/swizzle/reference functions as `core/staged_dot8.*`, `tests/test_v13_dot8_universal.cpp` | `VEGAJET_VJ110_DOT8` | `vj110_dot8_universal` |

Adaptations are explicit: current AGPL SPDX headers, clang-format-18, isolated lane
build wiring, and only the retained CPU portions of mixed integration tests. Host-Q4
PLE integration tests, tree legacy admission tests, and rank bench/admission tests
are excluded together with their unimported production wiring. The DOT8 addition
is a separate translation unit with its needed byte/FP16 helpers; the existing
`core/q4_dot8_repack.*` and quant planner are untouched. No algorithmic rewrite of
the oracle or IR-replaced engine is included. This experimental helper does not
make XOR-layout weights consumable by existing production GPU kernels.

Every option defaults to **OFF**. Even when ON, these libraries link only to their
own CPU tests/tools, never `vegajet_core`, `vegajet_models` or the inference CLI.
The old runtime environment toggles do not activate these build-only sidecars.
The guard and guard-contract ctests are always registered with label `vj110`.

## Verification commands

```sh
cmake -S . -B build-lane-default -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON
cmake --build build-lane-default --target vj110_sidecars -j2
ctest --test-dir build-lane-default -L '^vj110$' --output-on-failure
cmake -S . -B build-lane -G Ninja -DCMAKE_BUILD_TYPE=Release -DVEGAJET_CPU_ONLY=ON \
  -DVEGAJET_VJ110_FP_ORACLES=ON -DVEGAJET_VJ110_HOST_Q4=ON \
  -DVEGAJET_VJ110_TREE_PLAN=ON -DVEGAJET_VJ110_RANK_TIMING=ON -DVEGAJET_VJ110_DOT8=ON
cmake --build build-lane --target vj110_sidecars -j2
ctest --test-dir build-lane -R '^vj110_' --output-on-failure
ctest --test-dir build-lane -L '^vj110$' --output-on-failure
bash tools/privacy_audit.sh
```

The full **lane** ctest is the label selection, not all project tests whose targets
are owned by other lanes. Only the aggregate lane target is built (`-j2`). These CPU
results do not prove GPU parity, timing, module zero-spill, model quality, or rig ECC.
No GPU runtime/kernel is changed; no rig job is needed for these isolated imports.
The original staged CPU tests pass, but these helpers are experimental references,
not hardened production interfaces for untrusted tensor shapes or file inputs.

## Commit inventories

Each list is the complete `git log --oneline <snapshot>..<branch>` commit-ID sequence,
newest first; subjects remain available through the command above. Counts include
shared ancestors and are not summed as unique work. There are 191 distinct
commit IDs across these inventories. Diff summaries are full-tree snapshot-to-ref.

### `backup/v13-tree-gpu-clean`

Tip: `df106481754a12cab97faca1ed058775e63e38e2`. 71 commits.

`1171 files changed, 13822 insertions(+), 121416 deletions(-)`

```text
df10648 323e8ed 028cdff dda99ca f53abfa 25a03eb 097fffc feb048f 34d58f1 0c6d7a0
7c8efb1 d4c2f38 688b887 389dadd 7ed5e3a fe8a4ef d9409ad 35048db e0c9424 4baa67a
757c7c2 29b5093 d8b7198 91f3a50 dd0b7d8 9d6c841 de61e07 417f335 bbd79f9 2e2cff6
6774c1f 42452ac a9e5d97 ce80129 11583f6 a841c09 c697845 085916e a44be9b 3c5358f
813dbfe 1fdba68 7660d94 9eae2de be56c14 8348353 3847d24 e45c742 ab8dec9 9466c68
356f26c 08a8064 cac37cc 8920a7e 1acc107 db167aa d465a87 840331d df6bb79 c8e831d
cc0a453 ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f
f0705f4
```

### `feat/v1.3-tpn`

Tip: `ee339eb670698badd0b6f5652499a311ac4a053d`. 76 commits.

`1213 files changed, 20417 insertions(+), 120847 deletions(-)`

```text
ee339eb bb0c215 85cb6b7 9797017 00d15d0 8315e6d 09c01da 619b3f4 c1da083 b27d105
25a03eb 097fffc feb048f 34d58f1 0c6d7a0 7c8efb1 d4c2f38 688b887 389dadd 7ed5e3a
fe8a4ef d9409ad 35048db e0c9424 4baa67a 757c7c2 29b5093 d8b7198 91f3a50 dd0b7d8
9d6c841 de61e07 417f335 bbd79f9 2e2cff6 6774c1f 42452ac a9e5d97 ce80129 11583f6
a841c09 c697845 085916e a44be9b 3c5358f 813dbfe 1fdba68 7660d94 9eae2de be56c14
8348353 3847d24 e45c742 ab8dec9 9466c68 356f26c 08a8064 cac37cc 8920a7e 1acc107
db167aa d465a87 840331d df6bb79 c8e831d cc0a453 ebfa5ed a419673 5a132ba 4af412f
51e40aa b03f646 5bc684f b08a756 dface6f f0705f4
```

### `v12/asym-experts`

Tip: `c27103853c2b416cb5944c79be8c96194e401a92`. 3 commits.

`1132 files changed, 3440 insertions(+), 122144 deletions(-)`

```text
c271038 dface6f f0705f4
```

### `v12/barrier-iq2s`

Tip: `35a0e507c561607f7bb21a1f986babf974b390e4`. 3 commits.

`1130 files changed, 2964 insertions(+), 122164 deletions(-)`

```text
35a0e50 d574a79 f0705f4
```

### `v12/correctness`

Tip: `3529574a146fc1961c51fadb2178ac203f6497c0`. 4 commits.

`1131 files changed, 3096 insertions(+), 122175 deletions(-)`

```text
3529574 1d851d8 020bc15 f0705f4
```

### `v12/fixes`

Tip: `6213d962ee60db0e0f352dc3d9f687b73c5f4a2b`. 34 commits.

`1153 files changed, 7961 insertions(+), 121849 deletions(-)`

```text
6213d96 f50229e 9664983 f6ec6e4 9e879a0 b0a927c 9266dc1 1fd1bc3 eae4d56 b96674f
16f529a 8a3b189 3bc0015 847607f ebfd421 310b4a8 0352189 16ea7f3 5becd47 d465a87
840331d df6bb79 c8e831d cc0a453 ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646
5bc684f b08a756 dface6f f0705f4
```

### `v12/fixes2`

Tip: `efba961999ed612e6f272b7a504e6faab6c78ef7`. 39 commits.

`1160 files changed, 9421 insertions(+), 121850 deletions(-)`

```text
efba961 cf17a7a af1c1db 7f44b6b 35ef040 6213d96 f50229e 9664983 f6ec6e4 9e879a0
b0a927c 9266dc1 1fd1bc3 eae4d56 b96674f 16f529a 8a3b189 3bc0015 847607f ebfd421
310b4a8 0352189 16ea7f3 5becd47 d465a87 840331d df6bb79 c8e831d cc0a453 ebfa5ed
a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f f0705f4
```

### `v12/gdn-recur`

Tip: `5c4a379f582c38fc51d56827dc2089efa025c079`. 16 commits.

`1136 files changed, 5179 insertions(+), 121826 deletions(-)`

```text
5c4a379 d465a87 840331d df6bb79 c8e831d cc0a453 ebfa5ed a419673 5a132ba 4af412f
51e40aa b03f646 5bc684f b08a756 dface6f f0705f4
```

### `v12/m2m6`

Tip: `3174da43dda009a0dc60d0441fe70f41852b335e`. 68 commits.

`1167 files changed, 12322 insertions(+), 120828 deletions(-)`

```text
3174da4 acfd3e6 32b5fd9 098e5f8 a39cd16 c9ba10c b52cd17 98681c1 180506b 586969a
0bee65e 618bf04 d08a57b f431bb3 b7c707e 1e8fed2 c18a1e6 ff4b646 bb6d4f4 ce5af2e
71d4d6d cc9ccf4 0a3f60b 1373941 823d6d9 1e456ff a9b36f0 62c0e90 380daa0 e801906
642e577 b6dc7c1 269e3b9 35ef040 6213d96 f50229e 9664983 f6ec6e4 9e879a0 b0a927c
9266dc1 1fd1bc3 eae4d56 b96674f 16f529a 8a3b189 3bc0015 847607f ebfd421 310b4a8
0352189 16ea7f3 5becd47 d465a87 840331d df6bb79 c8e831d cc0a453 ebfa5ed a419673
5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f f0705f4
```

### `v12/parser-fixes`

Tip: `abf1976f44568f334121799da3ab850798759fac`. 31 commits.

`1146 files changed, 7542 insertions(+), 121057 deletions(-)`

```text
abf1976 2355c5c f051bce 336bb95 15982b7 918cc80 202850f 5ea1c64 f55efa2 3bc0015
847607f ebfd421 310b4a8 0352189 16ea7f3 5becd47 d465a87 840331d df6bb79 c8e831d
cc0a453 ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f
f0705f4
```

### `v12/runtime-fixes`

Tip: `f45e6901cfba5af0345a94f8d40470cfe3d3b81a`. 53 commits.

`1161 files changed, 10450 insertions(+), 121359 deletions(-)`

```text
f45e690 ad896fb 84d33dc 4ef846e 009aa78 d372fe4 4dd7ec0 8c8af6b 1373941 823d6d9
1e456ff a9b36f0 62c0e90 380daa0 e801906 642e577 b6dc7c1 269e3b9 35ef040 6213d96
f50229e 9664983 f6ec6e4 9e879a0 b0a927c 9266dc1 1fd1bc3 eae4d56 b96674f 16f529a
8a3b189 3bc0015 847607f ebfd421 310b4a8 0352189 16ea7f3 5becd47 d465a87 840331d
df6bb79 c8e831d cc0a453 ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f
b08a756 dface6f f0705f4
```

### `v12/serve`

Tip: `665db5e154f48e44e64bb129208b42c85a5d65ca`. 4 commits.

`1130 files changed, 3276 insertions(+), 122161 deletions(-)`

```text
665db5e d5f962d ee61adf f0705f4
```

### `v12/server-fixes`

Tip: `ac1592947947bf385d35d7b45b4680d902788004`. 43 commits.

`1158 files changed, 10494 insertions(+), 121908 deletions(-)`

```text
ac15929 83f770e 488f1c3 ed32802 ca94b62 def92bf ca97fab 269e3b9 35ef040 6213d96
f50229e 9664983 f6ec6e4 9e879a0 b0a927c 9266dc1 1fd1bc3 eae4d56 b96674f 16f529a
8a3b189 3bc0015 847607f ebfd421 310b4a8 0352189 16ea7f3 5becd47 d465a87 840331d
df6bb79 c8e831d cc0a453 ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f
b08a756 dface6f f0705f4
```

### `v12/spec-ctrl`

Tip: `abc3d0861a9a04af06d9fa2f1f3db240a1759133`. 3 commits.

`1129 files changed, 2866 insertions(+), 121762 deletions(-)`

```text
abc3d08 4eba39e f0705f4
```

### `v12/tree-verify`

Tip: `73070318ee1a876b69e514f9d5814ab2c87ceee3`. 3 commits.

`1133 files changed, 3281 insertions(+), 122140 deletions(-)`

```text
7307031 dface6f f0705f4
```

### `v12/verify`

Tip: `c23bc4fb7d2b1aa3b944bb5f4b698533c51bccba`. 4 commits.

`1130 files changed, 3367 insertions(+), 122142 deletions(-)`

```text
c23bc4f e6c7c74 dface6f f0705f4
```

### `v12/vocab-gemv`

Tip: `6eb20ca9eed3155e984a8323967c2f4db75eb106`. 3 commits.

`1131 files changed, 3283 insertions(+), 122142 deletions(-)`

```text
6eb20ca 7e4df62 f0705f4
```

### `v13/dot8-planner`

Tip: `fdd7bc10caf00a3726982ceb5c860b0a9ad3f82f`. 71 commits.

`1169 files changed, 13319 insertions(+), 120827 deletions(-)`

```text
fdd7bc1 62d5cdf b730dd9 3174da4 acfd3e6 32b5fd9 098e5f8 a39cd16 c9ba10c b52cd17
98681c1 180506b 586969a 0bee65e 618bf04 d08a57b f431bb3 b7c707e 1e8fed2 c18a1e6
ff4b646 bb6d4f4 ce5af2e 71d4d6d cc9ccf4 0a3f60b 1373941 823d6d9 1e456ff a9b36f0
62c0e90 380daa0 e801906 642e577 b6dc7c1 269e3b9 35ef040 6213d96 f50229e 9664983
f6ec6e4 9e879a0 b0a927c 9266dc1 1fd1bc3 eae4d56 b96674f 16f529a 8a3b189 3bc0015
847607f ebfd421 310b4a8 0352189 16ea7f3 5becd47 d465a87 840331d df6bb79 c8e831d
cc0a453 ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f
f0705f4
```

### `v13/oracles-offload`

Tip: `9d26367d2bf9c4017fd4646b7caac4c6c5fe2372`. 70 commits.

`1184 files changed, 15400 insertions(+), 120831 deletions(-)`

```text
9d26367 cbe323b 3174da4 acfd3e6 32b5fd9 098e5f8 a39cd16 c9ba10c b52cd17 98681c1
180506b 586969a 0bee65e 618bf04 d08a57b f431bb3 b7c707e 1e8fed2 c18a1e6 ff4b646
bb6d4f4 ce5af2e 71d4d6d cc9ccf4 0a3f60b 1373941 823d6d9 1e456ff a9b36f0 62c0e90
380daa0 e801906 642e577 b6dc7c1 269e3b9 35ef040 6213d96 f50229e 9664983 f6ec6e4
9e879a0 b0a927c 9266dc1 1fd1bc3 eae4d56 b96674f 16f529a 8a3b189 3bc0015 847607f
ebfd421 310b4a8 0352189 16ea7f3 5becd47 d465a87 840331d df6bb79 c8e831d cc0a453
ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f f0705f4
```

### `v13/placement`

Tip: `a570b85c015e359b01adbf446e0e675be8a7c803`. 78 commits.

`1226 files changed, 22238 insertions(+), 120850 deletions(-)`

```text
a570b85 a2a49b8 ee339eb bb0c215 85cb6b7 9797017 00d15d0 8315e6d 09c01da 619b3f4
c1da083 b27d105 25a03eb 097fffc feb048f 34d58f1 0c6d7a0 7c8efb1 d4c2f38 688b887
389dadd 7ed5e3a fe8a4ef d9409ad 35048db e0c9424 4baa67a 757c7c2 29b5093 d8b7198
91f3a50 dd0b7d8 9d6c841 de61e07 417f335 bbd79f9 2e2cff6 6774c1f 42452ac a9e5d97
ce80129 11583f6 a841c09 c697845 085916e a44be9b 3c5358f 813dbfe 1fdba68 7660d94
9eae2de be56c14 8348353 3847d24 e45c742 ab8dec9 9466c68 356f26c 08a8064 cac37cc
8920a7e 1acc107 db167aa d465a87 840331d df6bb79 c8e831d cc0a453 ebfa5ed a419673
5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f f0705f4
```

### `v13/tree-gpu`

Tip: `e55f24dfd039333e8eaaf1be4ae1f9dddabc6ec6`. 71 commits.

`1171 files changed, 13822 insertions(+), 121416 deletions(-)`

```text
e55f24d 494a12f 955a18e e966e86 c905be9 32b5fd9 098e5f8 a39cd16 c9ba10c b52cd17
98681c1 180506b 586969a 0bee65e 618bf04 d08a57b f431bb3 b7c707e 1e8fed2 c18a1e6
ff4b646 bb6d4f4 ce5af2e 71d4d6d cc9ccf4 0a3f60b 1373941 823d6d9 1e456ff a9b36f0
62c0e90 380daa0 e801906 642e577 b6dc7c1 269e3b9 35ef040 6213d96 f50229e 9664983
f6ec6e4 9e879a0 b0a927c 9266dc1 1fd1bc3 eae4d56 b96674f 16f529a 8a3b189 3bc0015
847607f ebfd421 310b4a8 0352189 16ea7f3 5becd47 d465a87 840331d df6bb79 c8e831d
cc0a453 ebfa5ed a419673 5a132ba 4af412f 51e40aa b03f646 5bc684f b08a756 dface6f
f0705f4
```
