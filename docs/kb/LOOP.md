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
