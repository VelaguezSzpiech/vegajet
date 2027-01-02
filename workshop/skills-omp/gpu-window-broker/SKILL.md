---
name: gpu-window-broker
description: "Use the workstation MI50 system GPUQ broker for bounded card reservations, queue diagnosis and membership verification."
---

<!-- workstation-gpuq:begin -->
## MI50 GPU access on this workstation
For GPU work read `/etc/workstation/GPUQ.md`. Use `/usr/local/bin/gpuq explain --cards 1` for JSON blockers (choose the required subset). Prepare on CPU without a reservation. Once authorized, use `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose LABEL -- COMMAND` with appropriate cards and limits. Inside use `gpuq verify`. No nesting, token commands, FREE/HELD parsing, or waiting on gpu.lock. Safety holds that lock continuously. Preserve visibility, stop flags and project approvals. Disjoint cards can run concurrently. Only run grants access.
<!-- workstation-gpuq:end -->

# GPUQ on this workstation

Use the system client `/usr/local/bin/gpuq` as your ordinary user from any harness. The NVIDIA desktop is outside this pool. Project approvals, thermal limits, stop flags and coordination requirements still apply. A technical grant alone gives no campaign or project clearance.

1. Prepare everything on CPU first. Documentation, builds without GPU execution, syntax checks and reading sysfs need no GPU window. Never hold cards while thinking, compiling or waiting on replies.
2. For a snapshot use `gpuq explain --cards 0,2` with the exact physical subset you need. JSON results are preflight_passed (exit 0), admission_closed (2), queue_conflict (3) and preflight_failed (4). A usage error can also exit 2. Treat transport errors and malformed output as unknown. Only a successful run grants access.
3. When authorized and ready, queue once. For example, `gpuq run --cards 1 --wait 30 --max-sec 120 --purpose inventory -- /usr/local/bin/gpuq verify`. Replace the final command with the actual workload. Default card selection covers all three. The default queue budget is 30 seconds. Explicit --wait -1 retains the legacy one-hour budget. Use --wait 0 for immediate scheduling or set a finite budget shorter than the harness timeout. Queue progress on stderr includes the waiting ID, blockers and remaining seconds. Keep stdout for the payload.
4. Inside the job use `gpuq verify` without tokens. GPUQ_CARDS and VJ_GPU_DEVICES contain physical IDs. ROCr, HIP and CUDA use dense local IDs starting at 0. Keep the assigned variables. Never nest gpuq. Where required put the project queue inside gpuq with matching cards and bounded waits. Keep the workload in the foreground and shut down all children before returning.
5. For contention, inspect `gpuq status` as JSON. Follow blocked_by IDs through earlier overlapping waiters. An unrelated reservation permits disjoint work. queue_clear_cards reflects scheduling only. Status mode managed covers global guards. Foreign KFD users and residual VRAM are additional preflight checks. check and await-free retain nothing. Do useful CPU work instead of polling. Cancel only your own waiter using its exact ID from stderr with `gpuq cancel ID`. Multiple agents share the same Unix account.
6. On interruption check status and ledger before retrying. Queue disconnects remove waiters. A granted job can survive the client. For foreground agent tasks use --stop-on-disconnect to send SIGINT to the foreground process group on client loss. Detached descendants can survive. Runtime limits request a graceful stop and the cgroup must empty before reuse. A countdown is an estimate. A lingering job needs inspection, never a database edit, reboot, device reset or force-clear by an agent. For closed admission report the reason and preserve all safety latches.

Ignore obsolete allocation instructions about FREE/HELD text, run/gpu.lock (continuously held by safety), per-home state, GPUQ_TOKEN, verify --token, load, release and --caps. Migrate old launchers before use. Preserve independent project approvals and checks. --loads is a declaration, --file is one bash script, and no special RAS exit code is guaranteed. Short session and purpose labels appear to the same UID and persist in the local ledger. Keep secrets out.

For operators see /srv/dev/projects/gpuq-coordinator/OPERATIONS.md.
