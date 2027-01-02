# Native low-effort English coding and edit prompts

MEASURED. Arithmetic mean per response over matched pairs reaching EOS in both arms. Every capped request is listed below, including zero visible outputs. First visible and completion include the whole cached cohort prefill. Throughput over all generated IDs excludes the first ID. Rates that include thoughts are distinct from visible rates.

Profile | Prefix | C | Prompts | Thought IDs | Visible IDs | First visible ms | Complete ms | Visible/s | All generated/s
---|---:|---:|---:|---|---|---|---|---|---
fast | 8192 | 1 | 2 | 386.5 → 220.5 (-42.9%) | 121.0 → 123.5 (+2.1%) | 1625.7 → 978.9 (-39.8%) | 1866.8 → 1334.1 (-28.5%) | 64.7 → 95.1 (+46.8%) | 283.6 → 277.5 (-2.1%)
turbo | 8192 | 2 | 2 | 538.0 → 135.0 (-74.9%) | 121.0 → 114.5 (-5.4%) | 2424.1 → 815.7 (-66.3%) | 2762.7 → 1161.6 (-58.0%) | 44.4 → 98.4 (+121.5%) | 253.0 → 247.5 (-2.2%)
max | 8192 | 4 | 3 | 355.0 → 175.7 (-50.5%) | 107.3 → 107.3 (+0.0%) | 2324.7 → 1372.4 (-41.0%) | 2676.6 → 1726.0 (-35.5%) | 45.0 → 64.2 (+42.7%) | 191.5 → 202.6 (+5.8%)
fast | 249984 | 1 | 2 | 1120.5 → 666.5 (-40.5%) | 140.0 → 128.5 (-8.2%) | 4314.8 → 2538.7 (-41.2%) | 4666.0 → 2838.7 (-39.2%) | 31.5 → 56.1 (+77.8%) | 277.2 → 278.7 (+0.6%)
turbo | 249984 | 2 | 2 | 1018.5 → 595.5 (-41.5%) | 136.0 → 125.0 (-8.1%) | 4881.3 → 2759.8 (-43.5%) | 5327.2 → 3026.9 (-43.2%) | 25.5 → 43.5 (+70.3%) | 225.3 → 249.1 (+10.6%)
max | 249984 | 4 | 2 | 520.5 → 101.5 (-80.5%) | 112.5 → 100.0 (-11.1%) | 3215.1 → 996.9 (-69.0%) | 3690.2 → 1491.6 (-59.6%) | 62.0 → 78.7 (+27.0%) | 190.3 → 187.3 (-1.6%)
fast | 1047552 | 1 | 1 | 0.0 → 0.0 | 142.0 → 142.0 (+0.0%) | 71.5 → 71.1 (-0.5%) | 506.5 → 503.7 (-0.5%) | 280.4 → 281.9 (+0.5%) | 326.4 → 328.2 (+0.6%)
turbo | 1047552 | 2 | 1 | 0.0 → 0.0 | 142.0 → 142.0 (+0.0%) | 71.8 → 70.8 (-1.4%) | 772.9 → 762.2 (-1.4%) | 183.7 → 186.3 (+1.4%) | 254.6 → 258.8 (+1.7%)

Capped requests (not paired as complete answers)
- ('max', 8192, 4, 'think-batch', 0.0, 0, 3) thought/visible 1535/0, first-visible unreached ms, wall 6993.493359 ms
- ('max', 249984, 4, 'think-batch', 0.85, 0, 0) thought/visible 1500/34, first-visible 6968.683637 ms, wall 7036.335706 ms
- ('max', 249984, 4, 'think-batch', 0.0, 0, 3) thought/visible 1535/0, first-visible unreached ms, wall 7640.624474 ms
- ('fast', 1047552, 1, 'think-edit', 0.0, 0, 0) thought/visible 819/0, first-visible unreached ms, wall 3144.281632 ms
- ('turbo', 1047552, 2, 'think-batch', 0.0, 0, 1) thought/visible 819/0, first-visible unreached ms, wall 3671.731379 ms
