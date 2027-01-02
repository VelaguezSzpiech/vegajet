FINAL — CLOSED BY OWNER. Do not resume Rescue. GPU HOLD remains. RESCUE-CLOSEOUT.md supersedes all earlier instructions and pins below. RESCUE-CLOSEOUT.sha256 indexes the preserved handoff. No controller authority is granted.

Historical checkpoint only:

2026-12-13 — GPU HOLD unchanged. Owner-authorized coordinator update supersedes the 12:08 UTC pin; preserve the hashed offline evidence unchanged.

realpath and sha256sum verified /usr/local/bin/gpuq and ~/.local/bin/gpuq resolve to the same installed executable, SHA-256 5353f63c37b6e9a4c375fa716a004fe13fe796c3c7e719887104a6fcf0581717. Installed self-test and 18 offline tests passed, including concurrent CPU clients through rig_queue.sh. No GPU clearance. At cutover two external vLLM clients held KFD without a GPUQ reservation. Recheck live ownership; do not terminate clients or nest reservations.

All live MI50 work requires /usr/local/bin/gpuq plus project-specific queues including tools/rig_queue.sh, unchanged admission requirements and hardware limits. Never launch via archived, staged or cached copies. Never bypass, replace, downgrade or independently modify the installed coordinator. Stop and investigate mismatches or held/expired reservations; never forcibly clear. No GPU work authorized by this update.
