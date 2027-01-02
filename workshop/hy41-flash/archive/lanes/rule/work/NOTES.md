# lane rule notes (Hy4.1 Iron Rule, gate, MRI)

## Where
- gate/ (own git repo): merge_gate.py (MODEL hy41_iq3s_tp3, 42 layers), math_engine/{engine/hy41_step.py, tools/build_hy41_spec.py,
  tools/fit_cost.py, specs/step, catalogs/COST_OBS.json + COST_FIT.json, tests/test_hy41.py, examples/hy41/}.
- rule/src tools/hy41_mri.py (+ _test) -> rule/work/GAPS.md. Commit only on hy41/rule.
- Every run through ../../heavy.sh.

## Commands (cwd gate/math_engine, prefix /srv/dev/projects/hy41-flash/heavy.sh)
    ./iron-rule step --model hy41_iq3s_tp3 [--context N] [--batch B] [--config knobs.json]
    ./iron-rule inspect|what-if|prove --hw 3x_mi50_gfx906 --model hy41_iq3s_tp3 ...   ; ./iron-rule sim --model hy41_iq3s_tp3
    python3 -B tools/fit_cost.py            # after every card round: reads COST lines and prefill's q8_t32 lines
    python3 -B -m unittest tests/test_hy41.py
    python3 -B /srv/dev/projects/hy41-flash/rule/src/tools/hy41_mri.py LOG...
After changing specs: tools/build_hy41_spec.py ../../tools-hy/header-xylo.bin; tools/seal_specs.py; put the printed digest into
engine/registry.py LOCK_SHA256; update the layout fractions (build_hy41_spec.card_fraction, hy41_step.MIRRORED) when core changes hy41_layout.hpp.

## State
- Fit: q8_dense 32 Qwen4 points: error 20.5 % fit, 27.1 % leave-one-out, 47.7 % held-out shape; old rule 38.9 %.
  iq_expert 106 DeepSeek IQ1_S points: 14.4 % held out; old rule 82.9 %. prefill Q8: 3 MEASURED points of lane prefill (2.4..4.6 TMAC/s).
- NOT measured for this model: decode rate of IQ2_XXS/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS (ESTIMATE 1.17 Tweights/s), kv attention, index scan,
  launch count of the real step, exchange with core's cells. COST/MRI line formats are in every lane's INBOX.
- Ceilings checked and annotated in COMMON.md.

## Next
1. New card logs: fit_cost.py; if a lane prints other formats, add a parser like gemm_lines(). Write forecast vs measured here.
2. Core's step trace: hy41_mri.py, owners in OWNER, send GAPS to coordinator.
3. DeepSeek gate versions announced after UPDATE 74 (ds41-iq1m/COMMON.md): copy step_model.py + STEP_HISTORY.json.
4. sim with real weights once VERIFIED exists (sample recipe; IQ decoders from lane ref or libggml).

## 22:40
- core's plain list: 920 launches/step on card 0 (tools/hy41_launches.cpp; binary and list in /srv/dev-bulk/builds/hy41/rule/).
  Forecast with it: 12.55 ms = 80 tok/s. 5 launches/layer: 9.3 ms; + even split 8.2; + hidden exchanges 7.0 ms (FORECAST).
- hy41_mri.py reads core's trace names and --launches lists. fit_cost.py reads "MEASURED fmt N gu|down ... us ... GB/s" probe lines.
- Waiting on cards (queue): kexp exp_1/q8_3/wide_1, any engine "MRI"/"MEASURED step" line. Then: tools/fit_cost.py, hy41_mri.py LOG --launches L,
  forecast vs measured here. draft/work/cards/mm1.log (BF16, 7 rows, 150-451 GB/s, 5 layers+tail 3.00 ms) is measured but outside the step model.

## 23:0x (round 2)
- gate/merge_gate.py: see its docstring; refusals = wrong numbers, missing correctness/address evidence, speed commit without proof.
  engine/critpath.py limit is off until catalogs/critpath_hy41/ exists (gate/crit_refresh.py TRACE POS ROWS [REPO COMMIT]).
- tools/hy41_crit.py reads TL lines (format sent to core, synth, flow); no engine prints them yet.
- fit_cost.py writes work/FORECAST.md (prior = catalogs/COST_FIT_PRIOR.json), hy41_mri.py appends it to GAPS.md.
  Next: rerun both after expert ("MEASURED fmt") or whole-step ("MRI", "TL") lines appear.

## 23:2x (round 3: real weights)
- tools/hy41_sample.py (needs VERIFIED-PART1) -> samples 55 MB in /srv/dev-bulk/builds/hy41/rule/samples, catalogs/HY41_{SAMPLES,WEIGHTS}.json.
- engine/hy41_weights.py: decoders (tests/test_hy41_weights.py compares with ggml), stats, FP32 order vs double, experts() from golden dumps.
- iron-rule sim: arithmetic passes 1e-6 with 64 lanes on all 161 sampled matrices; 16 lanes miss on 2 engram_hc_scale (F32, 1.1-1.4e-6);
  sequential FP32 misses on long Q8 (2.5e-6) and F32 (7.4e-6) rows. Activations are Gaussian (ESTIMATE).
- Header of the real file gives the same spec as the header copy (only the path differs).
- Open: after part 2 and ref's golden.sh: rerun sim (expert frequencies appear by themselves); feed real activations (ffn_norm, moe_routed_in) into arithmetic.
