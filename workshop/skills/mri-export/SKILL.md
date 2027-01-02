---
name: mri-export
description: Exports the full MRI data of a VegaJet engine on the MI50 workstation - where every microsecond of a token goes, per layer, part, kernel and card, against the memory floor - as an interactive page plus csv tables and a zip, and sends them to the user. Use when the user asks for the MRI results, a time breakdown, the full view, data to dig through or diagnose, or a before/after of a speed round, and after a new whole-step trace.
---

# MRI export: the full time breakdown as page and tables

For HY4.1 Flash, keep the 980K historical trace separate from new stock measurements. See [Pi setup and measured results](../vegajet/references/hy41.md).

Turns the trace of one whole decode step into `mri.html` (bars against the floor, heat map of all layers, one layer in order, every launch, experts, before/after, forecasts, all measured speeds), six csv files and a zip with the raw log. It only reads logs; only step 1 uses the cards.

## Steps
1. **Trace, if there is no fresh one of the current version.** Whole model on three cards, through the project's `card.sh ... -m trace`, engine flags `--profile --profile-case NAME`.
   **Always name ONE text.** Without `--profile-case` all texts end up in one median (happened with trace5). Short and long text are two traces.
   The log must have lines `MRI layer=.. part=.. card=.. us=.. launches=..`.
2. **Settings.** Copy the last `config.json` of the project (Hy4.1: `/srv/dev/projects/hy41-flash/mri/config.json`) and change:
   | Key | Meaning |
   |---|---|
   | `trace`, `before` | logs in `cards_dir`; `before` = trace of the earlier version, or null |
   | `plain_us`, `plain_source` | the same step on the cards WITHOUT stamps, same text, and where it was measured. The cost of a stamp follows from it |
   | `merge_parts` | parts that are one launch in only one of the traces, e.g. `{"ffn_in":"ffn_first"}` |
   | `kernels`, `order_file` | new kernel names; list of launches (`USE ...` lines of `tests/test_hy41_rows_step.cpp`) |
   | `page` | headline speeds (`tiles`, `tiles_end`), conditions (text, clocks, cap, date), what before and after are |
   | `runs`, `forecasts` | add the new runs, and each forecast with its measured value |
   Set again when weights or split change: `floors`, `floor_q_a`, `layer_bytes` (bytes of a card / 862 GB/s, DERIVED).
3. **Export:** `$HOME/.agents/skills/mri-export/scripts/export.sh CONFIG OUTDIR` (OUTDIR = scratchpad). `mri.html` and the csv files land beside the config.
4. **Check.** Read `mri-page.png`: no empty section, names not cut off. In the printed line, `net` equals `plain_us` and `launches` equals the launches of the step. The script stops at a part it does not know: give it a place in `order`.
5. **Send** `mri.html` and `mri-data.zip` in one SendUserFile call (`display: render`). Publish as a link only if the user asks.
6. **Say in chat,** short: the three to five largest gaps above the floor in us a token, what changed since the last trace, what comes next, and the limits of this trace.

## Rules for the numbers
- Gap = net of stamps minus floor. Rank by gap, not by time.
- Times are the slowest card of each layer. A site (card exchange) also holds the wait for the slower card.
- Two traces are two loads: differences under about 10 us a part are noise. A shorter part is not a faster step: only the whole step without stamps, both versions in one load, counts as speed.
- Attention grows with the text: compare it only between traces of the same text.
- Simulated values stay marked as simulated, floors as derived.

## Another model
Same scripts, own `config.json`: `model`, `order` and `what` (parts in running order, plain names), `floors`, `gbs`; `layer_bytes`, `waits_log`, `four_tokens` and `before` may be null, `runs`, `forecasts` and `simulator` may be `[]`. The engine must print the `MRI` lines above. Without `order_file` data the heat map works, but kernel names and the order inside a layer are missing.
