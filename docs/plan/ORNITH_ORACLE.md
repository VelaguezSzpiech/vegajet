<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Frozen Ornith legacy oracle — VJ-110

`models/ornith/ornith_gpu.cpp` is the numerical legacy reference, not a refactoring
or cleanup target. This lane changes **none of its bytes**, including whitespace.
The reviewed starting source is `74d343c3c9434bbe5edb3500180e06f4523f9e51` with SHA-256:

```text
e99785e6a2ee1c6b59328c8e060435037ba0b7518e726c03e4bfe715bdbcb596
```

**Refreshed 2026-12-01 (owner decision DEC-001, `docs/NEEDS_DECISION.md`):** the batched oracle-staging edits
(J1 `:4817` bounds fixes, golden-capture hardcode cleanup, default-off hooks for VJ-204/206/302/303; review in
`docs/ORACLE_STAGING_REVIEW.md`) were approved by the owner. Current frozen SHA-256:

```text
38dbff36a7e4d61e06453c57092054a656b2432d18c215a1e428fc6a6b98de05
```

**Refreshed 2026-12-02 (owner decision DEC-012, VJ-201 trunk coverage):** the pack hook in
`models/ornith/ornith_gpu.cpp` widened from "one contiguous run, no column list" to every dense-trunk upload
call the loader makes: `upload_fused_q4a8_tcc` now hands its whole `sources` vector (GDN qkv+gate+alpha+beta,
attn q/k/v, shared gate+up) and its column window to `pack::vjload::plan_call`, which serves a call only from
one stored group whose segments are exactly that call's sources at that call's strides. `upload_q8_tcc` uses the
same entry point. Default OFF is unchanged: with no `--pack`/`VEGAJET_PACK` every uploaded byte is the repack path
below, byte for byte. Current frozen SHA-256:

```text
d3943a5f0a26aca75627b9fa6526e2613fd66a2610a1586ac789b6480d488144
```

**Refreshed 2026-12-01 (owner decision, VJ-201 oracle hook):** the VJ-201 `.vjpack` load hook was approved by the
owner: the frozen runner gains default-OFF calls into `include/vegajet/vjpack_load.hpp` (selection, validation,
call planning), the two upload helpers take an optional `pack::vjload::Loaded*` that serves a call from the pack's
verbatim planes, and the loader opens/binds the pack from `--pack <file>` / `VEGAJET_PACK` only. With neither set
every upload repacks from the GGUF exactly as before. The change is listed in `docs/plan/VJ201_PACK_UPLOAD.md`
("The minimal oracle hook"); `tests/test_vjpack_oracle_identity.cpp` still proves the writer's planes are the
runner's own bytes at this hash.

The authoritative enforcement record is `tools/oracle_freeze.sha256`, one canonical
SHA-256 entry naming the fixed repository-relative source. `tools/check_oracle_freeze.py`
checks the file's raw bytes. It rejects missing files, malformed/duplicate records,
wrong filenames and hash mismatches. It never writes a new record or runs an inference.
The always-enabled `vj110_oracle_freeze` ctest/build target checks the tracked source;
`vj110_oracle_freeze_contract` tests success and failure using disposable fixtures.

## Intentional owner update only

A hash match is a drift guard, **not** a signature, approval, or numerical parity
proof: anyone who edits both files can change the baseline. Therefore an intentional
update requires owner review of the exact source diff and fresh parity evidence.
Agents must not refresh the checksum simply to make a failing test green.

From the repository root, after explicit owner approval:

1. Review `git diff -- models/ornith/ornith_gpu.cpp`, including layout, launch choice,
   scheduling and numerical changes. Prefer an external sidecar or IR implementation.
2. Preserve the previous source revision and golden outputs. Record compiler, model,
   exact inputs, settings and actual dispatched kernel chain for the old and candidate
   runs. Obtain the required parity/rig evidence; do not make new golden outputs from
   the candidate merely to erase a mismatch.
3. Only after acceptance, run:

   ```sh
   sha256sum models/ornith/ornith_gpu.cpp > tools/oracle_freeze.sha256
   python3 -B tools/check_oracle_freeze.py
   ctest --test-dir build-lane -L '^vj110$' --output-on-failure
   ```

4. Update this note and `oracle_artifact_manifest.json` with the reviewed source
   revision, new source digest and evidence reference. Commit source, digest and
   review note together. Changing the digest without the owner-reviewed explanation
   is not an allowed repair.

## What is and is not captured

`oracle_artifact_manifest.json` records the source freeze and this lane's actual CPU
build environment. GPU module hashes, model/tokenizer identity, exact input IDs,
generation settings and actual M-dependent kernel selections are **not captured**
on this CPU-only machine; corresponding manifest values are null, not invented.
The source hash does not pin headers, kernel modules, compiler, model weights, or the
runtime environment. This is not yet a reproducible hardware numerical-oracle bundle.
The owner must capture those fields on the rig before using it as GPU parity evidence;
never store model weights or activation dumps in git. No GPU runtime change in this
lane requires a rig job, and no new hardware parity or performance claim is made.

## Controlled sidecars

See [VJ110_STAGED_BRANCHES.md](../archive/plan/VJ110_STAGED_BRANCHES.md) for all staged-ref decisions,
source provenance, flags, and test commands. All five options default OFF and build
only independent CPU tools/tests. Turning them on cannot select a different legacy
kernel chain or inference engine. Future IR/AutoPack/AutoCut engine flags remain owned
by their respective lanes; this lane does not change those contracts or defaults.
