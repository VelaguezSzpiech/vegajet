Rescue closeout — 2026-12-13 — Neon controller

STOPPED by owner. No resumption, scheduled work, automatic retry, promotion or transfer of GPU clearance. GPU HOLD remains in effect. Root: /srv/dev-bulk/builds/vj-rescue-1213. All paths below are relative to this root.

Drain and ownership
Final session check, 2026-12-13 13:29 UTC: all returned Rescue background handles exited; no live delegated workers and no active session goal. No signals sent. proc_8b50bef9fa5d exited 1 in the earlier r0-suite.log run; later results below supersede that failure, not the original log. No pending action for Rescue. This record supersedes START, continuation and progress instructions. Do not resume from historical checkpoints.

Integrity: from this directory, sha256sum -c RESCUE-CLOSEOUT.sha256 checks the final handoff, patches, build artifacts, evidence and earlier manifest files. The manifest is not a GPU authorization or review signoff.

No live Rescue GPU job, queue submission, reservation or device handle was created. No GPU or host action at closeout. The active offline suites and packaging commands returned exit 0. Opus and Sonnet both completed; the superseded DeepSeek review returned interrupted. No outstanding Rescue worker handle known. No workstation-wide drain or clearance inferred. Historical evidence and both isolated worktrees preserved, not committed or installed.

Latest snapshot
r02.patch (SHA-256 7003a4360ccb77ba50d6f6916b199d97159ada4ac55f3f934b2ffc8a4d6fc768) is the cumulative patch. r02-A.patch and r02-B.patch compared identical; applicability checked on control and trial. r02-reviewed.delta is incremental only. Earlier r0.patch, service.patch, exact.patch and their handoffs are historical. HANDOFF.sha256, EXACT.sha256, SERVICE.sha256 and R0.sha256 verified unchanged.
Control: safe-A at d50aa3de44b22fb55358c86a097574eaa376e1a4 plus patch, native-A/.
Candidate: safe-B at 514b5f03c452b1ccf5298450179b655250198d4e plus patch, native-B/.
r02-builds.json binds the patch and prebuilt bench_op_moe_iq, hsaco/vj_kfd_base.hsaco and hsaco/vj_vm_moe_iq.hsaco. Build entries match r0-builds.json. r02_preflight.py and r02-preflight.log verified source deltas, build caches and parser-only A1/B/A2. r02_check.py is an offline plan/receipt checker, not an authorization. GPUQ 2026.12.13.2 installed client pin cb78b53e8254bdd1f576d1f0475e99b53b2d8005ff8b35de85db654e9dd92466. No coordinator edits.

Review and limits
Opus found persistent journal/RAS failures could hold a drained unit forever and global KFD checks conflicted with subset grants. Post-review edits retain locks until descendants and KFD clients drain; final health/journal failure leaves PAUSED and an inactive fence instead of retrying a permanent fault. Unknown KFD idle state still retains ownership. This isolated lane rejects subset plans and requires explicit whole-rig 0,1,2 admission; no such permission is implied. Stale fences, latches, tickets or unresolved ownership require operator investigation, never forced clearing. Managed compilation disabled; plan includes stop-on-disconnect. Sonnet flagged malformed job IDs (now checked as 32 lowercase hex) and physical selection in the separate sweep path (not admitted in this Tier 1 lane). No independent re-review of final edits. Six prior preemption failures associated with VLLM::Worker; trigger not established. See R0-QUALIFICATION.md and r0-kernel.log, r0-job.log, r0-pids.log.

r02-review-red.log records the three pre-fix failures. Final r02-reviewed-suite.log: 87 passed; r02-reviewed-integration.log: 17 passed. 104 offline tests only, including CPU process drain, mock membership and synthetic receipts. No live broker cancellation, device parity, speedup or supervised qualification established. Rescue is closed.
