# Resume prompt — paste into a fresh OMP session after the reboot

Continue the MI50 goal. Read `C:\Users\user\.omp\handoffs\2026-11-04-mi50-goal.md`,
`C:\Users\user\.omp\handoffs\2026-11-04-mi50-goal-results.md` and `E:\LocalAI\mi50\RUNBOOK.md`.

All pre-reboot work is done: modded Pro VII INF prepared, restore point 63 created, llama.cpp
Vulkan and CUDA+Vulkan builds working, Ornith-122B IQ3_XXS downloaded and verified, DFlash2
drafter converted with the mask embedding bit-exact, bench + sensor scripts ready.

Do this now:
1. If you have not yet: `pwsh -File E:\LocalAI\mi50\post-reboot.ps1` (accept UAC). Only works in
   the boot where driver signature enforcement was disabled (Startup Settings key 7).
2. Read `E:\LocalAI\mi50\post-reboot.log`: MI50 device OK? VRAM 16 or 32 GB? Does
   `llama-bench --list-devices` show a second, non-NVIDIA Vulkan device?
3. Cap the MI50 at 150 W (user requirement) and keep the 3070 cap untouched. Log temps with
   `powershell -File E:\LocalAI\mi50\gpu-temps.ps1` (PowerShell 5.1, not pwsh 7).
4. Benchmark with `E:\LocalAI\mi50\bench.ps1` and `E:\LocalAI\mi50\start-server.ps1`, starting
   with the 35B production GGUF on the MI50, then the 122B with hot-expert offload and the
   mask-patched DFlash2 drafter. Target: smartest model at >= 50-60 tok/s decode at >= 64K.
5. Append every measurement and decision to
   `C:\Users\user\.omp\handoffs\2026-11-04-mi50-goal-results.md`; friction to `~/.omp/reports/`.

Safety: ask before test-signing / Secure Boot / BIOS / HBM timing changes and before spend.
Do not break the production Ornith server on :18080.
