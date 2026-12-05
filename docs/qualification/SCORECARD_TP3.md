# Universal engine TP=3 scorecard (feat/universal-engine)

Rig: 3x MI50 (gfx906), PCIe only, 200 W/card caps untouched. Every run through gpuq, 100 ms telemetry, RAS read
before/after, kernel log scanned. "parity" = greedy 16-token text equal to the pinned llama.cpp golden
(first_diff_char = -1) for both golden prompts (capital-of-france, fibonacci).

| Model | Quant | Path | Parity | Decode | RAS | Faults | Peak HBM | Commit |
|---|---|---|---|---|---|---|---|---|
| Flint | Q8_0 | `vegajet run --universal --tp 3` | -1 / -1 | 89.9 ms/tok | 0 UE / 0 DE | 0 | -- | c83be8f |
| Qwen4-35B-A3B | UD-Q4_K_XL (experts -> lossless VJ_Q8_DP4A) | `vegajet run --universal --tp 3` | -1 / -1 | 124.6 ms/tok (1993 ms / 16) | 0 UE / 0 DE / 0 CE | 0 | 47 C | 6924f41 |
| Qwen3.8-Flash-Next | UD-IQ3_XXS | -- | pending (t3) | | | | | |
| Hy4-flash | AD-IQ2_S/IQ2_XXS | -- | pending (t3) | | | | | |

`vegajet serve --universal` (t4) re-runs all four through the HTTP API; this table is updated then.
