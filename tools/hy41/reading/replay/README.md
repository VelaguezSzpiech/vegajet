# Exact reader checkpoints

This private HY41 Spine v2 diagnostic passed one bounded device parity check at context 262144. Larger prompts, throughput and release certification remain open. The checkpoint uses the original model weights and tuned GPU modules.

## Measured 6n replay

The campaign acquired `prefixn1/live.json` with job `c40fe85a6b7d4d719054e25766841dda` and receipt SHA-256 `a7c4181523c3f487b9da69ecd634966b1a997e87b083c5a0126d064e4e49e975`. The server exited zero and the queue recorded a drained job. The observed HBM, junction and raw VrMem1 peaks were 62 °C, 75 °C and 115. The raw diagnostic used stock weights and draft generation was off.

| Turn | Prompt | Reused rows | Reader batches | First token, ms |
|---|---:|---:|---:|---:|
| Off | 2633 | 0 | 21 | 5477.94 |
| RAM save | 2633 | 0 | 21 | 5776.84 |
| Displace | 1024 | 0 | 8 | 2663.32 |
| RAM hit | 2633 | 2560 | 1 | 1226.85 |
| Snapshot hit | 2633 | 2560 | 1 | 1069.47 |

All four 2633-token turns matched the historical cold reference. The displacement matched the separate 1024-token reference. Each comparison covered twelve committed IDs, 36 rank results, the reader and all recorded tiles and pool selections. The trace timings each describe one request. The campaign has no release throughput estimate from this job.

The CPU recheck and campaign output are identical. Both `raw/boot1511/prefixn1-recheck-v1.log` and `prefixn1-delta.json` have SHA-256 `8b456cbd8196c6b9af0b72c7ef6d7907a48eaa0c386eb1f12a40af09fc79265b`. The result sets `exact_prefix_canary=true` and `certified=false`.

## What failed in the original job

The held result is `prefix6l1/live.json`, job `30f3f9e39d504126acdd63c1a99303e4`, SHA-256 `e6c30eb1db223b85527dd67977abbcd39666840d8b7a5f08602f5d7d7ac63a34`. The client reported `HOLD_DRIFT` and drained. All four 2,633-token requests produced the same 12 IDs. Both cache hits changed all 36 committed rank results, all 126 common verification tiles, and 924 of 1,536 selected pool coordinates relative to the cold request. Rank zero first changed from `419ed4c8` to `419e10ee`. Its first changed selection was index 43, from pool 47 to 48. The two hits also disagreed with each other on 30 verification tiles.

| Historical turn | Prompt | Reused rows | Native reader batches | First token, ms |
| --- | ---: | ---: | ---: | ---: |
| Cache off | 2633 | 0 | 21 | 5553.94 |
| Save RAM checkpoint | 2633 | 0 | 21 | 5713.33 |
| Displace session | 1024 | 0 | 8 | 2617.15 |
| RAM hit | 2633 | 2624 | 0 | 175.70 |
| Live hit | 2633 | 2632 | 0 | 56.01 |

These historical first-token timings include instrumentation. Neither hit qualifies as a speed result. The old code applied the 512-token prefill threshold to the remaining 9 or 1 tokens. Both resumed through the row decoder. The cold reader used 128-row batches with a 73-row tail. Restarting at 2,624 would split a pair of 64-row tiles even if the native reader were forced on. This explains the different execution paths. Actual numerical recovery still needs a device run.

## Native implementation

`install.py` applies a checked delta in a disposable copy of the unified engine. `shape.hpp` is compiled into both the prompt reader and the serving loop. The cut is `floor((prompt_size - 1) / width) * width`. Way 31 uses width 128. Way 26 uses width 64. The reader decision uses the full prompt size. Absolute row indices, buffer parity, tail size, padding, and the final packed verification step remain on the cold path. No new GPU entry points are used.

The progress callback checks all ranks before copying the window and raw rings at the cut. For a RAM save it also stages the existing `PrefixRam` spans. Publication follows successful generation. A partial read or generation invalidates live carry and leaves the staged entry unpublished. RAM integrity, session equality, token-prefix equality and the requested cut are checked before reuse. An extending prompt can start from an older valid boundary. Incompatible branches fall back to a full read. Explicit cache-off requests bypass checkpoint capture. The default unsupported case of an anonymous live session gets a full read.

The original RAM entry policy is retained for prompts of 513 through 32,768 tokens, subject to the 2 GiB entry cap. One same-session live ring can cover a longer prompt. It needs 35,782,656 host bytes per rank. This is a serial checkpoint diagnostic. It does not establish simultaneous context residency or multi-agent speed.

## Reproduction on CPU

All evidence paths below are local to this workstation. Use a fresh private output suffix for any reproduction. The build and native plan comparison use a scheduled heavy slot. The scripts reject changed inputs.

```bash
export P=/srv/dev/projects/hy41-flash
export W=/srv/dev/projects/vj-hy41-cert-1229
export B=/srv/dev-bulk/builds/hy41/cert-1229-1229
export Z="$B/raw/boot1511"
export Y="$W/tools/hy41/reading/replay"
export VEGAJET_HY41_PIN=/srv/dev/opt/vegajet-hy41/bab54646-thermal90
export VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
export DEV_BULK=/srv/dev-bulk HY41_HEAT_AUDIT=1 TMPDIR="$Z"
export TD="$(mktemp -d "$Z/replay-test.XXXXXXXX")"
export SUFFIX="$(date +%s)"
export BUILD="$Z/replay-build-$SUFFIX"
cd "$W"
"$P/heavy.sh" python3 -B "$Y/native.py" --build "$BUILD"
"$P/light.sh" bash -euc '
    cd "$BUILD/source"
    g++ -std=c++20 -O2 -Wall -Wextra -Werror -I. "$Y/test.cpp" -o "$TD/check"
    "$TD/check"
'
"$P/heavy.sh" python3 -B "$Y/plans.py" "$BUILD" "$Z/replay-plans-$SUFFIX"
"$P/light.sh" python3 -B "$Y/test_evidence.py" -v
python3 -B "$Y/evidence.py"
```

- `$Z/replay-build-{a,b}1/result.json` matched byte for byte. SHA-256 is `cca11b3527c9a98a492a15dd5c0ec603ae590ee4c88ed34bbe7c24b2e9d5bd7e`. Each output includes the reversible `replay.patch` and exact input digests. The replay host is `b1e361a4925b1e59ca42e39d6ce2f173240ef40e80e26a10f3239be0045c3351`.
- `$Z/replay-shape-v1.log` covers both widths and all 2,097,150 prompt lengths across the two sweeps, up to 1,048,575 with one output slot reserved. It covers 2,096,128 reader tails, 77,027 continuation tiles, five cancellations, 103 invalid sequences and 336 ring span checks.
- `$Z/replay-plans-v1/proof.json` compares 308 independently compiled cold and replay plans at 262,144, 524,288 and 1,048,576 context, including all 128 tail sizes near 980K. All 1,689,030 launch descriptors and 211,357,896 argument bytes matched. The 370,114,592-byte stream digest is `b4d52d867f78449c66f553fd875cad25f60e5a04e3cd7cddfa1de5aa4b5df135`. This comparison uses GGUF metadata, virtual addresses, matched absolute relay tags and no KFD. It cannot verify device memory or logits.
- `$Z/channels5-{a,b}/proof.json` matched at `78e9821e667b4b00e2baa1a0009deb4e19b3d7a049c904148d893257f2f1f571`. `reseal_6n.py` composes from the two original builds using the paired 6n guard. The earlier 6m guard was retired before hardware.
- `$Z/replay-evidence-6n-v5.log` covers the original failure, in-memory synthetic parser controls, publication chronology, exact reader and commit checks, package identity and the full retained replay path. The synthetic controls cannot enter device grading.
- The initial comparison omitted the 1,024-token displacement turn. Audit `audit_prefix1` showed that a one-bit reader tile change survived. The corrected final check replays that turn separately against the original cache-off displacement, including all 126 reader tiles, 36 committed rank results and 12 token IDs. The original witness is now rejected in `$Z/prefix-displacement-6n-v1.log`. Independent mutation tests also reject changes in the first reader rank, a later rank and the committed ID.
- After tightening campaign admission, `audit_prefix2` found missing pack and dispatch-count fields in the offline replay state. The checker now binds the actual package and stock weight identity and requires five distinct native event IDs. `$Z/replay-audit2-6n-v1.log` records the successful repeat of that witness. The permanent test replays the full collector checks against the archived clock and channel records and an in-memory synthetic report. It writes no service log or publishable receipt.

## First device gate and rollback

Only the campaign owner may stage the reviewed private replay package and run the approved collector after all thermal and queue checks. The matching 6n control package is `$B/live6n-readonly`, pinned at `c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c`. Keep that package unchanged for rollback. The replay seal is `335c6adaadcbc4c1212abefca4beb7d3b2e04f11eaef92e6b67d27a6280a22de` in `$Z/channels5-a/replay`. The collector parameters are `--stage prefix --ctx 262144 --seconds 500 --trace 2 --reset --prefix-ram` with that pin and a fresh output directory under `$B`. Use stock weights. Retain the output on any failure. Restore the approved control through the existing campaign mechanism after drain.

Use the independently captured digest immediately after collection while the collector inputs remain available. The archive checker is CPU-only.

```bash
python3 -B "$Y/evidence.py" --candidate "$B/$JOB_NAME" --receipt "$RECORDED_LIVE_JSON_SHA256"
```

The expected reader counts are 21, 21, 8, 1, 1. Both hits must restore 2,560 rows, with sources `ram` then `snapshot`. The only publication follows the second completed generation. The checker verifies the package, collector inputs, thermal evidence, channel and launch records, lease timeline, native order and every diagnostic phase. Four comparisons use the original 2,633-token cold control. The fifth uses its own 1,024-token control. A passing short test remains insufficient for production certification. Longer and ragged prompts, speculation, cancellation, real tools and concurrency require separate evidence.
