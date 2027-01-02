# Q07 stock teacher pilot

This is a private C++20 HY41 diagnostic for the 6n paired supervisor. Astra's second audit passed the CPU admission checks with zero P0, P1 or P2 findings. No teacher run, training result, quality measurement, throughput gain or production approval follows from that audit.

The local evidence root is `$DEV_BULK/builds/hy41/cert-1229-1229/qat_capture3`, abbreviated below as `$Q`. The two independent builds use authenticated raw6g and the existing tuned release arm. The original tap in `../capture.hpp` supplies the native frame layout and copying logic. Its environment-only entry point was incompatible with the campaign's environment filtering and random request IDs. `install.py` now injects an immutable allowlist at the same locations and a restricted request handler in both arms. Every non-probe engine module, the target weights and the shared thermal controls remain as in 6n.

| Item | SHA-256 |
|---|---|
| `host-{a1,b1}/result.json` | `5ddc6d831ea3294faa907646ad3f543d018f3ddb0608c2a887d59f1d227887f1` |
| `host-{a1,b1}/q07.patch` | `55af8b5a142e1c5ef937e13b7063dc995f2d6684de49ec607a92dcdc963fc21d` |
| Capture host | `d10765a1be5581bf94e0bda67cea0323af96068606db3d0251320d6340aa1ba1` |
| Stock control and rollback host | `359194607dddc838155ca68489a94198923047abff3c5775fe2ff59d7c563098` |
| Both request adapters | `630eb56a3879f6f6db823868b02c348f66a7cf08e1d2a134034aea4e7b435e65` |
| `packages-{a1,b1}/proof.json` | `231f09b4d480076f16794ec77ec35dde0df4768aec93dc628316da9cf4d2afda` |
| Control and rollback packages | `d3ebc8ed81c221e356fb6d0b33a068baf32cfc19514f22475514aaa9beceeac7` |
| Capture package | `27ce21bd8b50aab9820f11bda04e2e91dde938f869cb79387971cd395e8f6e10` |
| Paired supervisor | `ab376b29fca20cce8a942d1e4f31c9333776b542d29122d92f1f68efbe30c9d6` |
| Pilot `../qat_capture2/pilot/corpus.json` relative to `$Q` | `8ba1cf0c80472c9ff8212b79aeb78ab78d9058ef0c925e04f29a66f912f38bd7` |

## CPU proof

- `rows-v1.log` records 600 exact rank input addresses from the real fused-arm and rows-merge engines over four positions, four row counts, three ranks and five sparse layers. One-row LinInKA and multirow RmInKA both point to the buffers tapped before projection. These are CPU plans. Hardware parity remains a gate.
- `pub-v1.log` validates the six permitted request digests, rejects every single-token substitution, and checks 24 synthetic frames. A synthetic stream covers widths 4, 3, 2 and 1, all dense and native KV positions, exclusive publication and a separate SHA-256 calculation.
- `adapter-v1.log` exercises the completion handler and Engine.ask on CPU. The six native requests match the pinned wire records exactly. Thirty-two competing claims consume one slot. Duplicate JSON, nonfinite arguments, alternate routes and changes to policy are rejected.
- `teacher-v1.log` exposed one duplicated plane within a single frame surviving a recomputed hash. The fixed verifier checks each layer pair in every frame. `teacher-v4.log` passed all six groups including fabricated traces surrounded by archived 6n readiness, lease and pulse channels. All synthetic evidence stays outside measured results.
- `audit-1/AUDIT.md` found one P1. The original immutable packages could not create the shutdown marker. `private_copy.py` now makes an independent 0700 directory whose contents remain read-only. Acquisition rejects the 0500 archives. `audit-2/AUDIT.md` SHA-256 `28053e805f8110c1a5ddf9a687691ea2ff2e748cde0adc173c94510d4de75efd` records an independent drain test for all three roles, 726 distinct file inodes, 4 adapter and 6 teacher test groups. Both Astra CLIs stayed open after writing their reports and final verdicts. The completed review processes were closed explicitly, so their wrapper exit codes are 143. The review files and underlying test logs carry the findings.
- `bridge-v1.log` covers the downstream review boundary, duplicated and omitted leases, held-out leakage and incomplete evidence. No genuine 18-job matrix exists from this CPU work.

The receipt parser and handoff tests run without a reservation. Absolute paths are required because fixtures must stay on the designated bulk drive.

```bash
export DEV_BULK=/srv/dev-bulk
export TMPDIR="$DEV_BULK/builds/hy41/cert-1229-1229/qat_capture3/scratch"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=/srv/dev/projects/hy41-flash
"$P/light.sh" python3 -B test_adapter.py -v
"$P/light.sh" python3 -B test_teacher.py -v
"$P/light.sh" python3 -B test_bridge.py -v
```

## Collection and rollback

The campaign owner controls staging and scheduling. Use the existing approved thermal, card.sh, gpuq, shutdown and drain workflow. The only eligible candidates are separate owner-drainable copies such as `stage-control-v1`, `stage-capture-v1` and `stage-rollback-v1`. Recheck every pin before use. The original `packages-a1` and `packages-b1` directories are immutable references.

`collector.py` requires `--live --role control|capture|rollback --name CASE --pin PACK_SHA --out FRESH_DIR --seconds LIMIT --ctx 262144 --trace 1 --reset`. The collector uses the campaign's guarded protocol client. All six admitted prompts are English and generated from independently pinned text. Four Jinja2 train and two Click validation examples are disjoint by repository and digest. Packaging is held out and absent from the capture allowlists. The shortest training prompt `q07-train-jinja2-do-unique` uses 121 input tokens. The context setting is a native 262144-token allocation. These short probes do not exercise a filled long context.

Run each case in control, capture, rollback order under three distinct drained leases on the same boot. Each job accepts a single raw generation with the pinned IDs, 192-token budget, stock weights, no drafts, fresh cache and no streaming. Record each live.json digest independently after drain. Reject a result with fewer than nine generated tokens. Any failed, interrupted or mismatched run stays ineligible. Resume service through the existing rollback protocol using the unchanged stock baseline after the dedicated rollback test.

The capture writes exclusively to `$DEV_BULK/datasets/torchspec/hy41-q07-1229-1229/JOB/rows.hq07`. That directory must be private and the final data file must have mode 0400. The native commit marker binds the job, case, frame count, byte length and digest. Failed partial files are retained and cannot be mistaken for completed data.

For prompt length P and native generation length G, there are P+G−1 input frames, each 79,496 bytes. The last generated ID is stored separately in the 24-byte header. Each frame has the five rank-0 pre-projection dense inputs at layers 25, 29, 33, 37, 41, the normalized head input and five native 576-wide FP16 KV rows in indexed order. The exporter checks those rows again and assembles the KV layout needed by TorchSpec.

## Retained proof and handoff

`retained.py --case CASE --control DIR SHA --capture DIR SHA --rollback DIR SHA` validates the original external receipts and source inventory, thermal records, modules, ledger and drain. It enforces equality of committed IDs and all three ranks' score bits and word IDs, exact HTTP text and stop mapping, native case output and the full-pass BITS digest, then returns a pending-review record. The digest covers prefill and generated rows but is not a full-vocabulary logit dump.

The matrix supplied to `bridge.py INDEX INDEX_SHA` is a JSON object keyed by the exact six names from the roster. Each value contains three ordered [absolute receipt directory, external live.json SHA-256] pairs. The command recomputes all 18 observations and writes no data. Independent review must cover the exact matrix digest. Only `bridge.py INDEX INDEX_SHA --review AUDIT_MD AUDIT_SHA` can construct an input to the existing `../export.py`. The auditor's PASS must identify that digest. This handoff does not establish independent reviewer identity, which belongs to the campaign's separate audit lane.

The exporter then needs the pilot corpus, the reviewed index and a fresh destination under the private TorchSpec dataset directory. Run it in the existing CPU-only TorchSpec environment through heavy.sh. Use `vj spec preflight --engine hy41 --device cpu --data REPLAY --hidden-size 576 --json` on the real exported replay before training. Keep the target frozen. Training, held-out acceptance and loss, KL, coding and tool tests, target parity, group throughput and rollback remain separate gates. The six-turn corpus is a capture pilot only.
