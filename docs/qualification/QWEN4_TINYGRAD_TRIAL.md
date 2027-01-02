# Qwen4 raw prefill/decode: local transfer trial

This is a detached, synthetic-only measure of **the same native VegaJet build with its new paths off and on**. It does not install tinygrad, load external IQ4_XS weights, change live services, or establish that a three-card MI50 matches a single 7900 XTX.

**Native build prerequisite on public base `e7bcbe21`:** the Qwen engine already calls `m5n::HeatGuard::hard_stop()` after a failed thermal wait, but the public shared header lacks it. The native CLI therefore **does not yet build on a clean public checkout**. This branch restores the first-party memory planner and queue trace API, not a guessed VrMem1 implementation. Before the device steps, reconcile the **real, tested** guard from the workstation or its upstream publication, and rerun thermal regressions. Do not copy a production binary, skip the check or substitute a dummy flag. If that source is unavailable, stop at these offline checks. The production server, chat scheduler and prefix store are unchanged.

## What the public reference actually measured

The Tiny Corp's Jan 1 benchmark used [tinygrad `946049305`](https://github.com/tinygrad/tinygrad/tree/9460493058c95c3245874c6eddb6a7a3c8489987), `SLOP=2`, KFD, one 24 GB gfx1100 card, [Qwen4-35B-A3B UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-IQ4_XS), FP16 KV, 40,960 context, high reasoning, temperature zero, no speculation, one warmup, five formal runs (median), strictly serial HTTP. The one-time 108 s export was excluded. The posted prompt throughput at 1K/4K/32K was **4,203/4,752/4,878 tok/s**; decode was **148.6/174.9/158.7 tok/s**. The highest prefill and decode figures are from different contexts. Strata reported zero of forty fused prompt layers in that comparison. These are publisher results, not our measurements. The original prompt texts, generated length, exact power policy and scoring code are not established by the screenshot.

[The upstream kernel integration](https://github.com/tinygrad/tinygrad/pull/19556) is not evidence that these exact optimizations account for that whole gap. Native VegaJet already uses KFD. It runs **TP=3**, wave64, with a different supported weight mix and cache layout. The IQ4_XS pack contains incompatible expert and PLE formats: **do not point VegaJet at it**. Host preloading a static table is normal, not a routed-expert spill. A local comparison asks whether the engineering transfers on the current two-file [catalog recipe](../../engines/engines.json), not which engine wins a cross-hardware leaderboard.

## Native engineering transfers

| Synthetic arm | Work removed | Evidence, not an MI50 speed claim |
|---|---|---|
| `prefill-conv` | Eight wave64 rows per plain contiguous 8–128-row prefill tile. The ring keeps the last four **raw** inputs. Verify, pending replay, multiple sequences and position gaps stay on the original path. | 18 source-emulator/scalar checks and 14 compiled gfx906 IronGate replays passed bit-for-bit for outputs and ring. 31 VGPR, 26 SGPR, 12 KiB LDS, zero scratch/spills. |
| `pair` | One native BF16 launch instead of two for a one-row, unsharded **index** Q/K pair. | All 1,920 source-emulator outputs and 640 compiled-ELF outputs matched references. 31 VGPR, 20 SGPR, 8 KiB LDS, zero scratch/spills. Single-rank serialized forecast: 11.84 → 8.77 µs; original launches can overlap. |
| `head` | Compute the final prompt vocabulary projection only for the row consumed by the fixed trial. The full trunk, mixer, hidden-state streams, and all-row API remain. | 28 full vs terminal-row checks using real kernel sources and synthetic weights, including default Q6_K M=128, Q4, Q8 and exact ties. No hardware time claimed. |

[Original Qwen graph](https://github.com/tinygrad/tinygrad/blob/9460493058c95c3245874c6eddb6a7a3c8489987/slopkernels/models/qwen4/__init__.py) · [original convolution layout](https://github.com/tinygrad/tinygrad/blob/9460493058c95c3245874c6eddb6a7a3c8489987/slopkernels/models/qwen4/kernels.py). These are native VegaJet implementations, not a runtime swap or a port of RDNA3 matrix instructions.

On [historical MI50 traces](https://github.com/VelaguezSzpiech/vegajet-workshop/tree/82d116a6da380684a9475034346bc5b3e8c90535/logs/mri/all-engines-20261227/qwen4), the 30 selected convolution launches accounted for 680 µs of a 20,714 µs step on a 32-token cache tail at context 256; at context 118,048 they accounted for 665 µs of 22,723 µs. IronGate forecasts 27.86 → 8.36–8.42 µs for one M=32 convolution, about 101 → 23 µs at M=128. If the modeled M=32 ratio holds on hardware and other work stays fixed, those two historical steps would take **about 2.1–2.3% less time**, not four times less. Those traces do **not** measure the new kernels, cold long prompts, or sustained decode.

**Without a GPU:** build CTest targets `test_q4_tg_conv`, `test_q4_tg_index`, `test_q4_prompt_readout`, `test_q4_tg_synthetic` (libcrypto development package required), and `test_card_memory`. The latter two validate the fixed token-and-timing protocol and per-card admission. Optionally pass the approved native GGUF tokenizer header alone to `test_q4_tg_synthetic` to reproduce all three pinned prompt digests. With AMDGPU-aware `llvm-objdump` selected via `IRONGATE_OBJDUMP`, run the compiled kernel comparisons offline:

```bash
sh tools/q4/build_q4.sh "$B" --kernels-only  # cross-build and run all resource gates, no host or GPU
python3 tests/check_q4_tg_conv_isa.py "$B/vj_q4_lin_attn.co" "$B/vj_q4_tg_conv.co"
python3 tests/q4_tg_index_isa.py "$B/vj_q4_kquant.co" "$B/vj_q4_tg_index.co"
```

The recorded ELF checks used LLVM 21.1.8 targeting gfx906 with the corrected group-ID shim from [PR #25](https://github.com/VelaguezSzpiech/vegajet/pull/25). Old shims can silently give the wrong simulated workgroup identity. Use vendor HIP headers/compiler on the rig and rerun the unchanged resource gate. The source emulators, ELF simulator, guarded collector and actual MI50 are distinct evidence levels.

## Before the rig: build and pin the detached experiment

Use a new branch checkout, build outside the live install. Set `B` to the absolute candidate build directory, `G` / `P` to the approved native backbone / PLE files, and `D` to a new **private** results directory. Use the same binary, code objects and inputs for all arms; only the experiment selection varies. `identify` rejects wrong sizes before opening a weight for hashing and refuses a noncatalog SHA-256. Do not fetch models or the upstream IQ4_XS shards for this test.

```bash
umask 077
D=$(mktemp -d)
T="$PWD/tools/q4/live/tinygrad_trial.py"
python3 -B tests/test_vj_q4_tinygrad_trial.py -v
# Build once, following docs/OFFLINE_TESTING.md for the toolchain.
sh tools/q4/build_q4.sh "$B" --kernels-only && sh tools/q4/build_transfer_bench.sh "$B"
python3 "$T" identify --build "$B" --gguf "$G" --ple "$P" --out "$D/identity.json"
```

Keep these exact artifacts unchanged for every trial. The native executable has no network interface, user-provided prompt, session-history or transcript persistence, parked state, service restart or live server configuration. It uses only a fixed synthetic text fixture and the real native tokenizer/template. In a separate CPU probe on the native GGUF tokenizer header alone, the fixture's rendered high-effort template measured 62 tokens at one block plus one pad, +17 per block and +1 per pad. The native benchmark verifies exact context size, and generates a fixed budget of 48 greedy tokens without MTP. Only numeric evidence and SHA-256 checksums of little-endian uint32 token IDs are emitted; no token IDs or decoded strings are recorded. The three experiments are confined to explicit options in this detached executable, not ambient flags on the live inference server.

## Owner's leased MI50 trial

Only the station owner runs this section in an explicit local GPU window. Check `gpuq status`, physical locks and the guards in [rig policy](../RIG_POLICY.md) and [GPUQ](../../tools/rig/docs/GPUQ.md). Preserve junction/HBM pause-resume 88/78 and 71/64 °C, the live VrMem1 watcher and queue limits. Do not disable guards, change clocks, use turbo, CPU expert spill or guess an alternate pack. If admission, any required sensor/guard or the 175 W cap is unavailable, stop.

Run the following function from the repository root, one `arm` and exact context per process and lease. The foreground pipeline exits unsuccessfully if the native binary or collector fails. The collector does not start anything; it consumes only native sample records from standard input, checks them, and samples the read-only MI50 telemetry. The pending file is not a valid result until **all** enclosing commands return success. Other native stdout diagnostics are discarded and not persisted. Keep the queue's ordinary diagnostics private. This recipe never launches or changes a server.

```bash
trial_native() {
  local arm=$1 ctx=$2 out="$D/$1-$2.json" pending="$D/$1-$2.pending"
  case "$arm" in base|head|pair|prefill-conv|both|all|restore) ;; *) return 2 ;; esac
  case "$ctx" in 1024|4096|32768) ;; *) return 2 ;; esac
  [[ ! -e "$out" && ! -e "$pending" ]] || return 2
  if gpuq run --exclusive --power-cap 175 --wait 0 --max-sec 900 --stop-on-disconnect \
    --purpose q4-transfer --desc 'Compare two native Qwen paths using only synthetic tokens.' -- \
    bash tools/rig_queue.sh --rig --timeout 800 --label q4-transfer -- \
    python3 tools/vj/heat_guard.py -- \
    bash -c '
      set -euo pipefail
      # Remove every inherited Qwen experiment setting without altering queue/guard variables.
      for name in $(compgen -e VJ_Q4_); do unset "$name"; done
      export VJ_Q4_PREFILL_CHUNK=128 VJ_Q4_CACHE_PACKED=1
      "$1/vj_q4_transfer_bench" --kdir "$1" --gguf "$2" --ple-gguf "$3" --arm "$4" --context "$5" |
        python3 "$6" capture --arm "$4" --context "$5" --identity "$7" --out "$8"
    ' trial "$B" "$G" "$P" "$arm" "$ctx" "$T" "$D/identity.json" "$pending"
  then
    [[ -f "$pending" && ! -e "$out" ]] || return 2
    mv -n -- "$pending" "$out"
  else
    printf '%s\n' 'Trial failed; do not compare or promote the pending file.' >&2
    return 2
  fi
}

# First run one short smoke test. Verify the lease drained before the next arm.
trial_native base 1024
trial_native head 1024
trial_native restore 1024
python3 "$T" compare "$D/base-1024.json" "$D/head-1024.json" "$D/restore-1024.json"
```

For each candidate, use a fresh private output directory and copy the already verified `identity.json` into it. Repeat the above bracketing at `4096` and `32768`; test `pair` and `prefill-conv` independently before any interaction. Option `both` enables head + pair, option `all` enables head + pair + prefill-conv. Keep the 128-token prefill chunk and packed cache common to every arm. `VJ_TG_BEGIN` must precede exactly six native rows; `VJ_TG_DONE`, emitted after native teardown, is required. The collector rejects incomplete or duplicate samples, nonzero cached or draft tokens, other active chats, a missing raw-path proof, missing counters or malformed checksums, and any output count other than 48. It also checks 175 W, 30.2 GiB and HBM/junction at nine row/start/end boundaries and refuses nonzero or missing UMC UE/DE. These are not transient peak samples or a substitute for the independent guard and the station's continuous telemetry.

Every arm/context has **one unscored warmup and five formal repetitions**. The report computes **prompt tokens / native prefill time**, **47 post-first tokens / native decode time**, and native wall time, excluding startup and teardown. No HTTP TTFT is measured or implied. The first token arises from prefill. Matching SHA-256 checksums of native prompt and generated token IDs are the parity gate for this fixture, not a held-out task or logit oracle. `compare` rejects mismatched prompts, outputs, build/weight pins, hardware evidence or repetitions. It labels an inactive path `not_observed_for_all_runs`, never a measured gain for that feature. Every enabled path must dispatch in all five samples for a covered row. Do not add single-arm deltas.

## Decision and fleet follow-through

1. Reject on numerical/greedy reference mismatch, changed task results, missing dispatch, >30.2 GiB on any card (including continuously observed peaks), unexpected routed-expert spill, RAS errors, unstable clocks or thermal stops. Compare startup/export and peak VRAM separately; do not mix these into decode.
2. Compare candidate medians against **both** base and restore. Report absolute times and baseline drift, not just percent. Repeat with the order reversed. Keep a feature experimental unless its **intended** phase wins beyond observed base-to-restore noise and no material regression appears in the other phase or wall time. The small five-run screen is not a significance test. A prefill-only change need not improve raw decode. Never claim these are new 7900 XTX measurements.
3. This detached synthetic comparison does not enable any production feature. A subsequent independently reviewed serving integration and protected real-task qualification would be needed. That separate evaluation should start at C=1, C=4 and then the known 16- and 30-chat profiles **only if** their resident weights/KV/workspaces stay within 30.2 GiB per card. Record fixed context per lane, verified task outcomes, aggregate and slowest/per-chat tok/s, p95 TTFT, no routed-expert spill, 175 W caps, thermal pauses and full wall time. Keep real inputs/traces under existing private local owner policies. Do not extrapolate this raw C=1 result to the swarm; no throughput number here has been measured on the MI50.
