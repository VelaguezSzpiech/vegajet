# MI50 Windows bring-up — runbook

## Done so far
- AMD Software PRO Edition 26.Q1 (Radeon Pro VII) downloaded + extracted:
  `E:\LocalAI\mi50\drivers\pro26q1.exe`, `...\drivers\extracted\Packages\Drivers\Display\WT6A_INF`
- Stock INF `u0197745.inf` only lists `PCI\VEN_1002&DEV_66A1&REV_06`; our MI50 is `REV_01`,
  subsystem `08341002`. So the stock signed driver does NOT bind.
- Modded copy: `E:\LocalAI\mi50\drivers\WT6A_INF_mi50\u0197745.inf`
  adds `DEV_66A1&SUBSYS_08341002` and generic `DEV_66A1`, names "AMD Radeon Instinct MI50".
  This invalidates the WHQL catalog signature -> needs signature enforcement off (user approved temp).
- Restore point created: "Before MI50 modded Pro VII driver", sequence 63, 2026-11-04 19:15 UTC.
- Prebuilt upstream llama.cpp Vulkan b12110 extracted to `E:\LocalAI\mi50\vulkan-b12110`.
  `llama-bench.exe --list-devices` works today, sees only the RTX 3070.
- User decisions: temp "[quote removed]" first, permanent test-signing only
  if the temp test works. MI50 power cap 150 W. Never touch the 3070 cap (150 W / 1500 MHz).

## Pre-reboot prep added (20:15-21:15 UTC)
- Vulkan SDK 1.4.363.0 installed at `C:\VulkanSDK\1.4.363.0` (winget, UAC approved).
- `build-vulkan.cmd` -> `src\build-vulkan\bin` (Vulkan only, works, device list verified).
- `build-both.cmd` -> `src\build-both\bin` (Vulkan + CUDA sm_86, `GGML_BACKEND_DL=ON`,
  `GGML_NATIVE=OFF` + `GGML_CPU_ALL_VARIANTS=ON`; NATIVE=ON is rejected with BACKEND_DL).
  Both need `set CC=cl`, `set CXX=cl` and `-DCMAKE_C/CXX_COMPILER=cl`, plus `VULKAN_SDK` set.
- `gpu-temps.ps1` — run with `powershell.exe` (5.1), not pwsh 7. `bench.ps1` = pp/tg + 16/32/64K
  depth + sensor samples into `results\<name>.log`.
- Models: `H:\LocalAI\models\Ornith-1.5-122B-UD-IQ3_XXS.gguf` (46.6 GB, aria2),
  `Ornith-35B-DFlash-bf16.gguf` (772 MB, converted OK),
  `Ornith-122B-DFlash2-bf16.gguf` (1.9 GB, converted **without** the mask embedding — see below),
  `DFlash2-122B\` (safetensors + `mask_embedding.pt`, made from the sidecar),
  `hf-122b`, `hf-35b` (tokenizer/config), plus 122B shards 00001 + 00062 for the target
  `model.language_model.embed_tokens.weight` / `lm_head.weight`.
- DFlash2 mask fix: converter `conversion/qwen.py:924` only reads `mask_embedding.pt` and wants
  `model.embed_tokens.weight`; the 122B target calls it `model.language_model.embed_tokens.weight`.
  Plan: build a mini target dir with that tensor renamed + config + tokenizer, reconvert so the
  draft GGUF carries the patched embedding table. Without it DFlash2 acceptance ~halves.
- Python env `E:\LocalAI\mi50\venv` (torch cpu, transformers, gguf, safetensors, huggingface_hub).

## Pre-reboot prep COMPLETE (21:35 UTC)
- `Ornith-1.5-122B-UD-IQ3_XXS.gguf` fully downloaded: 49,515,667,712 bytes, GGUF verified
  (899 tensors, file_type 17 = IQ3_XXS). 58 min at ~13 MiB/s average.
- `Ornith-122B-DFlash2-mask-bf16.gguf` (4.91 GB) is the drafter to use: mask row 248077 verified
  **bit-exact** vs the sidecar. `Ornith-122B-DFlash2-bf16.gguf` = no-mask A/B control.
- `Ornith-35B-DFlash-bf16.gguf` (772 MB) ready for the 35B fallback.
- Both builds work: `src\build-vulkan\bin`, `src\build-both\bin` (CUDA0 + Vulkan0 both listed).
- Everything below this line is what remains; nothing else needs to be downloaded first.

## Next: one-time boot with driver signature enforcement disabled
1. Reboot into the recovery menu (hold Shift while clicking Restart, or `shutdown /r /o /t 5`).
2. Troubleshoot -> Advanced options -> Startup Settings -> Restart.
3. Press **7** = Disable driver signature enforcement.
4. Log in, then run (accept the UAC prompt):
   ```
   pwsh -File E:\LocalAI\mi50\post-reboot.ps1
   ```
   It installs the modded INF, rescans, prints the MI50 state and the Vulkan device list,
   and logs everything to `E:\LocalAI\mi50\post-reboot.log`.

## After that
- Confirm VRAM size (16 vs 32 GB) and that Vulkan sees the MI50.
- Cap MI50 power at 150 W before sustained load; log temps (passive card, needs airflow).
- Benchmark Ornith-1.5-35B-A3B (21 GB file:
  `H:\LocalAI\models\Ornith-1.5-35B-A3B-Abliterated-TIEL_Calibrated-MTPv2-21G-ICE.gguf`,
  MTP head works, `--spec-type draft-mtp --spec-draft-n-max 2`).
- Stretch target: Ornith-1.5-122B with hot-expert offload across MI50 + 3070 + RAM.
- Results go to `C:\Users\user\.omp\handoffs\2026-11-04-mi50-goal-results.md`.
