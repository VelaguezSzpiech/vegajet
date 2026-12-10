# Local optimization loop

Keep task specs under `state/` when they include local inputs. A task is JSON:

```json
{
  "id": "decode-rank-skew",
  "objective": "Reduce raw decode wall time without changing greedy token IDs.",
  "metric": "ms/emitted token",
  "ceiling": 5.0,
  "allowed_files": ["core/vm_split_policy.cpp"],
  "tier": 2
}
```

Optional `xray_brief` points to a capture under `runs/`. The `judge` object can supply benchmark inputs such as `model`, `model_id`, `prompt`, `tp`, `tokens`, `op`, `op_arg`, and `op_gpu`. A spec's latency ceiling is an objective, not permission to bypass the judge. Tier 3 requires the model and prompt; the loop prepares fresh baseline and candidate checkouts for each comparison. Set `VEGAJET_ROCM_PATH` to initialize GPU builds.

```sh
tools/vj_pack_task.py --task state/decode.json --output state/TASK.md
tools/vj_loop.py --task state/decode.json --tier 2 --max-iters 5 --worker-cmd 'my-worker "$VJ_TASK_FILE"'
tools/vj_loop.py --task state/decode.json --tier 2 --max-iters 5 \
  --worker-cmd 'tools/vj_raw_worker.py --base-url http://127.0.0.1:8080 --model "$VJ_WORKER_MODEL"'
```

The command runs from the candidate worktree and receives `VJ_TASK_FILE`, `VJ_TASK_ID`, and `VJ_WORKER_ID`. Use only trusted commands: a Git worktree is **not** an operating-system sandbox. The worker edits the named files and exits; it does not commit, run the grading stage, or create build outputs in the checkout. The controller rejects out-of-scope changes (including ignored additions), removes the task card before grading, and fast-forwards only the exact judged candidate. Promotion of a changed candidate always requires privacy; native changes require ISA, and rig promotion also requires CPU smoke. A Tier 1 no-op is allowed, but an edit needs a real operator benchmark. Use `--build-root` to choose disposable build storage; by default the loop uses `DEV_BULK` when set. After five consecutive non-passing attempts for one ID, supply a new architectural spec. A machine or hardware blocker ends the loop without retrying.

The raw worker sends the task card and allowed source files to the specified endpoint. Use a local endpoint for private content, or explicitly choose where that content can be sent. For authenticated endpoints supply `--api-key-env NAME`; it reads the key from the named environment variable without putting it in the task card or request logs. The endpoint must return a unified diff or `NO_CHANGES`.

## Frontier queue and compile-time sweeps

The numbered specs in [`docs/specs`](../specs/) target raw M=1 only. Start with `00_unblock_hy4_sub4_alignment.json` using the bootstrap command in [WORKERS.md](WORKERS.md). The broken parent cannot supply a Hy4 parity reference, so an archived CPU-green diff is not a keep. Use the same raw prompt and TP for all arms, and retain exact IDs for each architecture check.

Rank eligible work with `python3 tools/vj_orchestrate.py next --xray "$XRAY_BRIEF"`. It skips valid SQLite plateaus and uses the largest measured finding per task as the runtime fraction, avoiding double-counting rank or tag overlaps. `--completed 00_unblock_hy4_sub4_alignment` is a human attestation after verification, never inferred from an archive-only run. Use `python3 tools/vj_world_model.py --help` to record follow-up hypotheses against their parent SHA.

Use `python3 tools/vj_opt_store.py --invalidate "$RUN_ID"` to remove stale evidence from views and task cards without deleting history. For a parity-checked measured win, attach a real comparison with `--evidence "$RUN_ID" --tag "$TAG" --baseline-ms "$BASELINE_MS" --architecture gfx906 --pattern "$PATTERN"`; `python3 tools/vj_kb_retrieve.py --tag "$TAG"` returns the top three measured improvements.

For standalone operator tuning use a warm, dedicated build, no concurrent builds, and a clean tracked module. Compile knobs are opt-in plain integer `VJ_TUNE_*` defines. A bounded sweep uses only the existing Tier 1 gate/bench, saves its local logs under `runs/`, and restores the original if no candidate beats both baselines by >1%. It leaves a reviewed candidate source edit, not a commit or a Tier 3 keep.

```sh
python3 tools/vj_autotune.py --isa-build "$GPU_BUILD" --op gemv \
  --source ops/kernels/vj_sub4_dot8_gemv.hip --knob VJ_TUNE_SUB4_MIN_WG=3,4,5
```

Compilation and lease time count toward the under-20-second budget; a cold build or uncompleted sweep rejects rather than keeping partial results.
