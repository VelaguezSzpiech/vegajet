# Stage 3 DeepSeek-V4.1-Flash-1214 — GOLDEN CHECKPOINT (2026-12-20 00:57)

## GOLDEN LIVE-CERTIFIED MILESTONE (`checkpoint-recipe-e-1m-live-pass` @ `b267f3a`)
- **Pack on NVMe:** `$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-e` (`87.948 GiB`, `18,110` tensors, `5,440`E real 40L REAP `94.85%` saliency + `55/55` super-expert pins + `40L` Qronos `VJH1` + `--q3-refit hybrid` + `--q4-refit` + `44E` optimal DSpark + verbatim FP8 Engram).
- **LIVE 3× MI50 `1M` Context (`1,048,576`) + `M=12` Certification (`run04_recipe_e_1m_m12_clean`) — 100% PASS:**
  - `TP=3 ctx=1048576 head=fast; M=12 granted ranks 0/1/2; zero logged serial verify fallbacks; paired SHA match; max TMem 52–55 °C; Swap 0 B; Loaded in 181.22s`
  - **Prose64:** **`114.92 tok/s`** clean (`95.00` MRI) · `mean_accept = 2.333` (**2.41×** vs Recipe D's `0.967`!) · `E = 2.909 tok/step` (**`+44.8%`** vs Recipe D's `79.35 tok/s`!)
  - **Repeat LONG128:** **`286.67 tok/s`** clean (`273.10` MRI) · `mean_accept = 10.636` · `E = 11.636 tok/step` (**`+67.3 tok/s`** over `golden-ds41-mtp` `219.37`!)
  - **Code64 (cold LRU):** **`134.22 tok/s`** clean (`125.46` MRI) · `mean_accept = 3.200` · `E = 4.267 tok/step`
- **Live `run04` MRI Bottlenecks Targeted by Wave 23 (10× Astra, 5 `openai-codex` + 5 `openai-codex-2`):**
  - `Prose64`: `gpu_wait=22.17`, `expansion=2.40`, `DSpark=2.08`, `gather=1.56`, `residual=1.10`, `submit=0.90`
  - `Code64`: `gpu_wait=26.26`, `gather=3.36`, `DSpark=2.41`, `residual=0.59`, `submit=0.55`
  - `Repeat128`: `gpu_wait=39.52`, `expansion=1.52`, `submit=0.54`, `residual=0.47`
- **In Flight:** `task-2080` (checkpointed `teacher_16.vjlg` on Card 1) + Wave 23 (`w23_01..w23_10`, 5 `openai-codex` + 5 `openai-codex-2`).
