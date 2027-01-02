# Qwen real-OMP failure — 59afbb,2026-11-15

Status: UNFIXED; no accepted real-use deployment. Full continuation: $HOME/.omp/handoffs/2026-11-15-59afbb-qwen-flint.md.

Confirmed: run results/runs/20261114T2340Z-59afbb-qwen-real-omp failed in a real OMP session after successful read tool calls. Exact local model/no fallback is in raw/omp-events.jsonl; eight tests remained failing. Backend first prompt11240tokens,257.5prefillt/s,119outputs6.71decode/s; raw/server.log lines460–513.

Kernel evidence run/castagna-qwen27b-59afbb/oom-kernel-evidence.txt proves a40GiB MEMCG OOM killed llama-server PID209172 at anonRSS41850500KiB; Docker events reportedexit137. No guardtrip. This proves why the server disappeared, NOT why host allocations grew so large. Do not claim a higher cap or shorter API prompt solves real use.

Usernowrequests native-host tests with memory safety and onlyrealOMPacceptance. start.sh is STILL Docker-specific and omp_real.py STILL invokes dockerstop; native launcher/process-groupcleanup/memorywatch notimplemented. Matching6.4.4runtime export bg_15 targets SamsungSSD $MNT/h/ai-runtime-work-59afbb/rocm-6.4.4; completionunknownathandoff. Do notmixHIP6binarywithHIP7libraries.

Newstorageblocker: at2026-11-14T23:59:21Z Codinghad0free; whyitrefilledUNKNOWN. Myearlierfailed2.1GBexport+emptybackupcleanupwasexplicitlyapprovedandcompleted. Nootherdeletionauthorized. Resolvecapacitywithowners; allbulkartifactsgoHperdocs/DECISIONS.md.

Nextdiscriminatingcheck: afterspace/runtimeverification, adaptnativehostlauncherwithguard/lease+MemAvailablewatch, thenrunactualOMPread/edit/8tests andfollow-upunderfresh1ba150GPUhandoff. Inspectmemorygrowthandnativeevents; noAPIbenchacceptance.
