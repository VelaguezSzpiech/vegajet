# Q08 full-head overlay validation

**CPU evidence for 2026-12-29.** This is a separate alternative-weight experiment. The source bytes reached the pinned VegaJet C++20 `DirectFile` consumer. Generation quality, tool accuracy, GPU stability, GPU throughput and coding tasks per hour remain unmeasured by this check. No active service or hardware setting changed.

## What was measured

The historical table covered the first plane of each of the 339 Q8_0 tensors. For 84 multi-head tensors that left 4,524 K/V heads at their stock values. The first 339 planes still match the historical overlay exactly. All 4,524 additional planes now match the corresponding local upstream bytes and differ from stock. The other 255 tensors each have one plane. The overlay contains 4,608 K/V heads and 4,863 planes in total.

| Check | Observation | Receipt below `q08-eval/` |
|---|---|---|
| Two original GGUF shards | 78,550,032,672 bytes, both full SHA-256 values match the pinned revision | `sources/check.out`, `sources/SHARDS.sha256`, `sources/{before,after}.txt` |
| Full table | 339 rows, 3,783,942,144 bytes, 551,276,544 more bytes than the historical overlay | `verify/evidence/tensors.jsonl` |
| Native CPU reader | 4,863 plane digests and 339 overlapping whole-tensor digests match source | `probe/direct/native.stdout`, `verify/evidence/planes.jsonl` |
| Coverage at normal teardown | 3,783,942,144 of 3,783,942,144 distinct bytes, exit 0 | `probe/direct/native.stderr` |
| Incorrect table and payload SHA-256 | Both exited 97 on real files before returning any payload | `probe/direct/wrong-{table,payload}.{json,stderr,stdout}` |
| Stock restoration | A fresh process with no preload matched all 4,863 archived stock digests | `verify/evidence/stock.stdout` |
| Duplicate QA derivations | Both arms reproduced all 235 files and modes, including all 198 HSACOs | `qa-{a2,b2}/proof.json`, `tests-02/run.log` |

`verify_full.py` reparsed the source and base GGUF directories and checked inventories, dimensions, quantization, offsets, row strides, lengths, head counts and packed offsets. Each source plane was compared byte for byte with the published payload in bounded chunks and hashed against the independent consumer output. Each whole tensor was checked against its pin and the second consumer pass. The first pass hashes planes, the second hashes overlapping full tensors. Exact coverage uses the union of served intervals. Duplicates cannot fill holes.

A full source hash took 68.84 s with 3,256 KiB peak RSS. The full probe including two deliberate rejections took 100.74 s and 24,820 KiB. Its positive child took 93.31 s including in-process SHA-256 verification of the 72,238,177,280-byte base shard, the payload and both consumer passes. The source comparison and fresh stock read took 19.22 s and 51,744 KiB. These are CPU and storage timings. Service startup still includes the whole-base check.

## Identities and evidence

The campaign root is `B=$DEV_BULK/builds/hy41/cert-1229-1229`. The sealed packs live under `O=$B/q08-eval`. The source revision is `8d96ace875b6aa88e6a5e63922361092b8b846f7`. Source shards stayed in `$AI_WORK/hy41-q08-sources-$REV`. The published overlay stayed in `$AI_MODELS/tencent/hy4.1-flash-unbound-v1-full-q8_0`. The private model view `$AI_WORK/hy41-q08-view-eb608031ec44d385` contains links only. It references the original five stock assets and the published overlay.

| Artifact | SHA-256 |
|---|---|
| `overlay.bin` | `c7902111b18717391e24a12bea873b00955570f2307922900895f3eb9a1789a2` |
| `overlay.tsv` | `ecf12ea855a6926cb9ef84c181e7e0726bf92ae9aa1dd5efe23fe01b35843148` |
| Published `receipt.json` | `195732bd974b0d8c73d59328bfdc6a1325bc9e0e69fee87a3c152275e343b88c` |
| `build/consumer` | `03a29f1dd026ae666de5b1e1b0d584bc21f811d3c5876061ad0afff587412b4a` |
| Production `build/exact.so` | `2775571fe153d6856721fc410d02dda0b43d62afe95de48e6b5442fc6df4a4d8` |
| `verify/evidence/proof.json` | `eb608031ec44d3858b2f261b42d731e7b77571bf20a57545737799ee2822faa0` |
| `qa-a2/proof.json` and `qa-b2/proof.json` | `de90a68fd122953af5e00704b2e926ba432b76936fedc1f744c0371ca11bd991` |
| Native `hy41_flash` | `359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098` |
| Paired `guarded.py` | `ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6` |
| Derived `hy41_serve.py` | `59a369d628cbd8ea91bec6ff7fe589de2e212bd1a053c30c78e94c7663469af5` |
| `assets.json` | `68c14e1d05ea30d4e84a8571d5b51c0a319a4ac9f039f6e5d9d3b78a27673b10` |

## Original QA-only packs

| Arm | Parent `live.sha256` digest | Derived `live.sha256` digest |
|---|---|---|
| `raw` | `c5f976dddd8a95e443c6fa1262bfb56312fc791ccb920f4545691b58191c969c` | `6e6f6cc8a4eb57eb059993814cce929b55d0f87067eae3a58ef793a1046f6735` |
| `numeric` | `33a994aa1301012249f5ae65c1efca5c43a785c6622e52cf68905bcd0eedfea1` | `8051723e2ca87d1ab70b4106d194a428316b48b2081f43de3a664be10862b6ea` |

`raw` preserves the 6n text handler and is for raw controls. Keep tool-call evaluation on the separately pinned numeric handler. The arm name alone does not disable drafting. Compare identical request-level controls within each arm. `--stock` omits the preload. The default experimental arm sets the exact loader and both content digests for the native child only. `weights` retains the historical wire label. `overlay_sha256` identifies the requested alternative or is null for stock.

Only `assets.json`, `models.size`, `hy41_serve.py`, `overlay.so`, `runtime.sha256` and `live.sha256` change relative to each parent. The host, tuned modules, tokenizer, handler, arm, Q8 DFly2.1 draft, 0.80 threshold, guard, telemetry and sealed launchers stay unchanged. These packs support one active slot. Their CLI refused four chats.

## Q08 packs with the strict RAS reader

The revised releases replace only `telemetry.py` and its inventory entry in the original `qa-a2` builds. The observer SHA-256 is `6f13fdd91c986aa8096576080fc4bb3093b622a8daa35480f57327c28a294973`. Keep the original and revised inventories separate when replaying receipts.

| Campaign archive | Purpose | Revised `live.sha256` digest |
|---|---|---|
| `ras-builds/q08-raw-a` | Raw control and full-overlay diagnostics | `51eac13eee0ad28732507a6608156f6ba012c1ff228225d36a636487f7fea18a` |
| `ras-builds/q08-num-a` | Stock and full-overlay quality arms, one launch each | `25bdd0b6c7e4eba198b753e417da28efd2415ab819040e959a83f23a0f9c7c8f` |

Use the numeric release for both direct and routed tool diagnostics. Neither release qualifies as a timed T03 build. The following CPU evidence was collected with the original QA-only packs.

`tests-02/run.log` records 12 dry runs and 12 comparisons against the original native commands for stock and full overlay with Q8 cache at 262144 and Q5 at 524288 and 1048576. The test extracts the actual pinned adapter methods, intercepts `Popen` before process creation and checks all arguments and child variables. It also checks 48 simulated health responses, 48 inherited override or identity rejections, eight CLI rejections, ten pack precondition failures, 12 corrupted proof rejections and the refusal to replace an existing QA output. The health simulations include missing thermal frames, loading and engine loss. The final replay took 4.33 s with 79,784 KiB peak RSS.

The first two preparations `qa-a1` and `qa-b1` had identical arm seals. Their outer proof records the earlier pack script, preserved in `source-a1/`. The final script derives the expected first-shard suffix from the pinned base and bounds the manifest read. `qa-a2` and `qa-b2` differ from the first outer proof only in the pack script digest. `probe/acquisition.py` preserves the source used to capture the DirectFile run before the second-stage source comparison was added.

## Repeat the offline checks

Use the pinned campaign tree, an unprivileged user and the workstation wrappers. The short check reads the receipts, program files and small metadata. It calls `serve.sh check` and `vegajet-run serve hy41 --dry-run`. It never loads weights for inference.

```bash
set -euo pipefail
umask 077
B="$DEV_BULK/builds/hy41/cert-1229-1229"
O="$B/q08-eval"
T="$DEV_PROJECTS/vj-hy41-cert-1229/tools/hy41/overlay"
PROJECT="$DEV_PROJECTS/hy41-flash"
export TMPDIR="$O" PYTHONDONTWRITEBYTECODE=1
"$PROJECT/light.sh" python3 -IB "$T/test_full.py" "$B"
```

Derive an additional pair only in a fresh `qa-*` directory under `O`. The second invocation against the same directory fails. The existing model view is validated. The optional `--create-view` is solely for the first creation of a missing private view.

```bash
"$PROJECT/light.sh" python3 -IB "$T/pack_full.py" "$B" "$O/qa-replay"
cmp "$O/qa-a2/proof.json" "$O/qa-replay/proof.json"
```

### Full acquisition in a fresh campaign tree

The original `build/compile.log` and `build/inputs.sha256` record the compiler commands and dependencies. For a separate, coordinated large-I/O replay, point `B` at a fresh absolute build root with the pinned `native/` source tree and both `overlay2/verified.json` and `overlay2/coverage.jsonl`. The production consumer relies on assertions. Do not define `NDEBUG` or `Q08_SYNTHETIC_ONLY`. The following creates new receipts without changing any source weights.

```bash
set -Ceuo pipefail
umask 077
O="$B/q08-eval"
mkdir "$O" "$O/build" "$O/sources" "$O/probe" "$O/verify"
export TMPDIR="$O" MEM=450M PYTHONDONTWRITEBYTECODE=1
H="$PROJECT/heavy.sh"
REV=8d96ace875b6aa88e6a5e63922361092b8b846f7
S="$AI_WORK/hy41-q08-sources-$REV"
LIB="$AI_MODELS/tencent/hy4.1-flash-unbound-v1-full-q8_0"
cd "$O/build"
"$H" g++ -std=c++20 -O2 -Wall -Wextra -Werror -fPIC -shared -pthread \
    "$T/exact.cpp" -lcrypto -ldl -o exact.so
"$H" g++ -std=c++20 -O2 -pthread -I"$B/native" -I"$B/native/include" \
    "$T/consumer.cpp" -lcrypto -o consumer
cd "$O/sources"
python3 -IB - "$T" "$S" >SHARDS.sha256 <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import layout
for item in layout.SHARDS:
    print(item['sha256'], Path(sys.argv[2])/Path(item['path']).name, sep='  ')
PY
mapfile -t inputs < <(cut -c67- SHARDS.sha256)
stat -c '%d %i %s %y %z %n' "${inputs[@]}" >before.txt
"$H" sha256sum -c SHARDS.sha256 >check.out
echo 0 >rc
stat -c '%d %i %s %y %z %n' "${inputs[@]}" >after.txt
cmp before.txt after.txt
"$H" python3 -IB "$T/verify_full.py" "$B" "$LIB" "$O/probe/direct"
"$H" python3 -IB "$T/verify_full.py" "$B" "$LIB" "$O/verify/evidence" --sources "$S"
```

Fresh proofs include absolute paths, file identities and timings, so their digests change. Compare tensor and plane evidence independently before selecting a new proof for a new campaign. `pack_full.py` accepts only this campaign’s pinned proof. The stat gate protects a previously hashed, quiescent local inventory. It is not a filesystem snapshot.

## Interpretation and rollback

Keep the sealed copies read-only. The ordinary guarded staging path needs a private writable parent for job logs and its temporary native transcript. An admitted TP3 run must operate on a separately verified stage. Compare the stock and full overlay with matching prompt IDs, cache policy, handler, draft mode and output cap. Reject an overlay result without the expected successful loader start and final completion lines inside that job’s native log.

```text
OVERLAY on: 339 tensors, 3783942144 bytes
OVERLAY exact: 3783942144 of 3783942144 bytes, COMPLETE
```

The receipt proves which byte ranges the pinned reader served. A full HTTP inference process still needs its own native log, orderly exit, unchanged guards and normal campaign verification. Health labels alone cannot prove this. For rollback use the unmodified parent with explicit stock selection and compare against a fresh matched stock run. No pack here was activated, admitted as a speed winner or certified for deployment.
