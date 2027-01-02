#!/usr/bin/env python3
"""sim_shortlist_savings.py -- exact byte / ms / tok/s accounting for the 32K DSpark draft shortlist.

Reads the calibrated constants straight out of `../calibrated_ds41_sim.py` (run as a module, printed output
discarded) so nothing here can drift from the simulator.  Both DSpark draft paths are priced with **their own**
byte constant, because the simulator uses two:

    dsp_draft_gen2 = 5 * (0.290 / BW_NATIVE_GEN2 * 1e3 + 0.16)      # 560 GB/s, full-vocabulary charge
    dsp_draft_pw24 = 5 * (0.120 / BW_NATIVE_PW24 * 1e3 + 0.14)      # 620 GB/s, labelled "Full Opt + 32K"

Applying the shortlist means multiplying only the BYTE term by 32768/129280 = 0.25347 (the +0.16/+0.14 term is
launch/host overhead, not bytes).  The two paths must then be read differently:

  * gen2 (0.290 GB/step) is the honest full-vocabulary baseline -> its delta is the real gain of this work.
  * pw24 (0.120 GB/step) already carries a "+ 32K" label in the simulator and is only 2.42x below gen2, not
    3.945x, so it appears to bake in *some* footprint reduction already.  The 3.945x cut is therefore NOT applied
    to it here -- doing so would double count.  `pw24_incremental` shows what applying it would give, marked as
    double-counted, only so the numbers cannot be accidentally quoted.

Nothing here touches a GPU.
"""
import json
import os
import runpy
from contextlib import redirect_stdout
from io import StringIO

WORK = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(os.path.dirname(WORK), "calibrated_ds41_sim.py")

VOCAB = 129280
SHORTLIST = 32768
SL_FRAC = SHORTLIST / VOCAB                  # 0.25347  (1/3.9453)
RATIO = VOCAB / SHORTLIST                    # 3.9453125x
BLOCK = 5                                    # dspark_block_size: 5 Markov steps per draft block
ROWS_PER_RANK = (43094, 43093, 43093)        # w6 DSPARK_SPEC section 3: vocab sharding of the 129,280 rows
D_MODEL = 5120
MARKOV_DIM = 256

buf = StringIO()
with redirect_stdout(buf):
    sim = runpy.run_path(SIM)
BW = {"gen2": sim["BW_NATIVE_GEN2"], "pw24": sim["BW_NATIVE_PW24"]}
STEP = {"gen2": sim["step_m6_gen2"], "pw24": sim["step_m6_pw24"]}
DRAFT = {"gen2": sim["dsp_draft_gen2"], "pw24": sim["dsp_draft_pw24"]}
# the byte charge and the fixed term literally inside dsp_draft_* (read back out of the formulas above)
SIM_BYTES = {"gen2": 0.290, "pw24": 0.120}
FIXED = {"gen2": 0.16, "pw24": 0.14}
SIM_LABEL = {"gen2": "DSPARK M=6 (Gen2, tau=3.5-4.0)",
             "pw24": "DSPARK M=6 (Full Opt + 32K + w9 LRU, tau=3.5-4.0)"}


def fp8_bytes(rows, d):                       # 1 byte/weight + one ue8m0 byte per 32x32 block
    return rows * d + ((rows + 31) // 32) * ((d + 31) // 32)


# ------------------------------------------------------------- independent byte views of ONE draft step
LMHEAD_FP8 = max(fp8_bytes(r, D_MODEL) for r in ROWS_PER_RANK) / 1e9
MARKOV_HEAD = max(r * MARKOV_DIM * 2 for r in ROWS_PER_RANK) / 1e9
VIEWS = [("sim gen2 constant (full vocabulary)", 0.290),
         ("sim pw24 constant (already labelled +32K)", 0.120),
         ("first principles: FP8 LM-head shard only", LMHEAD_FP8),
         ("first principles: LM head + Markov bias head", LMHEAD_FP8 + MARKOV_HEAD)]

views = []
for name, per_step in VIEWS:
    full, sl = BLOCK * per_step, BLOCK * per_step * SL_FRAC
    v = {"view": name, "gb_per_step": per_step, "gb_block": full, "gb_block_sl": sl,
         "saved_gb_block": full - sl}
    for tag in ("gen2", "pw24"):
        v[f"saved_ms_{tag}"] = (full - sl) / BW[tag] * 1e3
    views.append(v)

# ------------------------------------------------------- the actual simulator patch, per path, own constant
paths = []
for tag in ("gen2", "pw24"):
    draft_full = BLOCK * (SIM_BYTES[tag] / BW[tag] * 1e3 + FIXED[tag])
    draft_sl = BLOCK * (SIM_BYTES[tag] * SL_FRAC / BW[tag] * 1e3 + FIXED[tag])
    saved = draft_full - draft_sl
    row = {"path": tag, "label": SIM_LABEL[tag], "bw_gbs": BW[tag], "gb_per_step": SIM_BYTES[tag],
           "draft_ms_before": draft_full, "draft_ms_after": draft_sl, "draft_saved_ms": saved,
           "step_ms_before": STEP[tag], "step_ms_after": STEP[tag] - saved,
           "charge_patch": f"dsp_draft_{tag} = 5 * ({SIM_BYTES[tag]} * {SL_FRAC:.8f} / "
                           f"{BW[tag]} * 1e3 + {FIXED[tag]})",
           "double_counted": tag == "pw24", "tau": []}
    for tau in (3.5, 4.0, 4.5):
        row["tau"].append({"tau": tau,
                           "toks_before": 1000.0 * tau / STEP[tag],
                           "toks_after": 1000.0 * tau / (STEP[tag] - saved),
                           "delta_toks": 1000.0 * tau / (STEP[tag] - saved) - 1000.0 * tau / STEP[tag]})
    paths.append(row)


# ---------------------------------------- reconciliation of the brief's own two headline numbers
# The brief describes the baseline as "reading the full 129,280-vocab FP8 LM-head 5 times during DSpark's 5-token
# draft", i.e. a 0.290 GB/step charge at the pw24 bandwidth.  The simulator's pw24 line instead charges 0.120.
# Both readings are computed so the claimed "-1.7 ms/step" and "+25..35 tok/s" can be located exactly.
RECON = {"brief_baseline_pw24": 0.290, "sim_pw24": 0.120, "bw": BW["pw24"], "fixed": FIXED["pw24"]}
_step_verify_only = STEP["pw24"] - DRAFT["pw24"]          # everything except the draft byte term
_draft_brief = BLOCK * (RECON["brief_baseline_pw24"] / BW["pw24"] * 1e3 + FIXED["pw24"])
_draft_brief_sl = BLOCK * (RECON["brief_baseline_pw24"] * SL_FRAC / BW["pw24"] * 1e3 + FIXED["pw24"])
RECON.update({"step_before": _step_verify_only + _draft_brief,
              "step_after": _step_verify_only + _draft_brief_sl,
              "saved_ms": _draft_brief - _draft_brief_sl,
              "tau": [{"tau": t,
                       "toks_before": 1000.0 * t / (_step_verify_only + _draft_brief),
                       "toks_after": 1000.0 * t / (_step_verify_only + _draft_brief_sl)}
                      for t in (3.5, 4.0, 4.5)],
              "saved_ms_if_subtracted_from_sim_step": STEP["pw24"] - (STEP["pw24"] - (_draft_brief - _draft_brief_sl)),
              "toks_if_subtracted_from_sim_step": [{"tau": t,
                       "toks_before": 1000.0 * t / STEP["pw24"],
                       "toks_after": 1000.0 * t / (STEP["pw24"] - (_draft_brief - _draft_brief_sl))}
                      for t in (3.5, 4.0, 4.5)]})


def tau_of(p):
    return 1.0 + sum(p ** k for k in range(1, BLOCK + 1))


def p_of_tau(tau):
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if tau_of(mid) < tau:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


sens = []
for row in paths:
    for t in row["tau"]:
        p0 = p_of_tau(t["tau"])
        tau_min = t["tau"] * row["step_ms_after"] / row["step_ms_before"]
        p_min = p_of_tau(tau_min)
        sens.append({"path": row["path"], "tau0": t["tau"], "p0": p0,
                     "tau_breakeven": tau_min, "p_breakeven": p_min,
                     "agreement_floor_frac": p_min / p0})

cov = {}
rep_path = os.path.join(WORK, "shortlist_report.json")
if os.path.exists(rep_path):
    rep = json.load(open(rep_path))
    cov = {"insample_overall": rep["calib"]["overall"]["token_cov"],
           "heldout_split_overall": rep.get("heldout_calib_split", {}).get("overall", {}).get("token_cov"),
           "heldout_real_text": {f["name"]: f.get("token_cov") for f in
                                 rep.get("heldout_real_text", {}).get("files", []) if not f.get("skipped")},
           "topk": rep.get("tradeoff", {}).get("topk", []),
           "strata": rep.get("tradeoff", {}).get("strata", [])}

json.dump({"ratio": RATIO, "shortlist_fraction": SL_FRAC, "block_steps": BLOCK,
           "rows_per_rank": ROWS_PER_RANK, "bandwidth_gbs": BW, "step_ms": STEP, "draft_ms": DRAFT,
           "byte_views": views, "sim_patch": paths, "reconciliation": RECON, "sensitivity": sens, "coverage": cov},
          open(os.path.join(WORK, "savings.json"), "w"), indent=1)

print("=== 32K DSpark draft shortlist: exact byte / ms accounting ===")
print(f"129,280 / 32,768 = {RATIO:.4f}x fewer draft LM-head rows per Markov step "
      f"(byte term x {SL_FRAC:.5f}); draft block = {BLOCK} steps")
print()
print(f"{'byte view of ONE draft step':44s} {'GB/step':>8s} {'GB/block':>9s} {'@32K':>8s} "
      f"{'save@560':>9s} {'save@620':>9s}")
for v in views:
    print(f"{v['view']:44s} {v['gb_per_step']:8.4f} {v['gb_block']:9.4f} {v['gb_block_sl']:8.4f} "
          f"{v['saved_ms_gen2']:8.3f}ms {v['saved_ms_pw24']:8.3f}ms")
print()
print("=== what the simulator patch does, each path with its OWN byte constant ===")
for r in paths:
    flag = "  <-- ALREADY LABELLED +32K: this delta is double counted" if r["double_counted"] else ""
    print(f"[{r['path']}] {r['label']}{flag}")
    print(f"   {r['charge_patch']}")
    print(f"   draft block {r['draft_ms_before']:.3f} -> {r['draft_ms_after']:.3f} ms "
          f"(saves {r['draft_saved_ms']:.3f} ms/block at {r['bw_gbs']:.0f} GB/s)")
    print(f"   M=6 step   {r['step_ms_before']:.2f} -> {r['step_ms_after']:.2f} ms")
    for t in r["tau"]:
        print(f"     tau={t['tau']:.1f}: {t['toks_before']:6.1f} -> {t['toks_after']:6.1f} tok/s "
              f"({t['delta_toks']:+.1f})")
print()
print("=== reconciling the brief: full-vocabulary 0.290 GB/step charged at the pw24 bandwidth ===")
print(f"   step without the draft byte term = {_step_verify_only:.2f} ms")
print(f"   brief baseline (0.290 GB/step)   {RECON['step_before']:.2f} ms -> 32K {RECON['step_after']:.2f} ms "
      f"(saves {RECON['saved_ms']:.3f} ms)")
for t in RECON["tau"]:
    print(f"     tau={t['tau']:.1f}: {t['toks_before']:6.1f} -> {t['toks_after']:6.1f} tok/s "
          f"({t['toks_after']-t['toks_before']:+.1f})   <- honest: full-vocab drag stays in the baseline")
for t in RECON["toks_if_subtracted_from_sim_step"]:
    print(f"     tau={t['tau']:.1f}: {t['toks_before']:6.1f} -> {t['toks_after']:6.1f} tok/s "
          f"({t['toks_after']-t['toks_before']:+.1f})   <- the brief's figure: subtracts from the unmodified "
          f"0.120 GB step, so it needs the baseline to have been charging 0.290 all along")
print()
print("=== acceptance sensitivity (tokens/step = 1 + sum p^k; break-even = same tok/s as before) ===")
for s in sens:
    print(f"  [{s['path']}] tau0={s['tau0']:.1f} (p0={s['p0']:.3f}) -> break-even tau {s['tau_breakeven']:.3f}, "
          f"needs p >= {s['p_breakeven']:.3f} (= {100.0*s['agreement_floor_frac']:.1f}% of p0)")
if cov:
    print()
    print("=== measured coverage of the built shortlist ===")
    print(f"  in-sample 5-domain tokens        : {100*cov['insample_overall']:.3f}%")
    if cov.get("heldout_split_overall") is not None:
        print(f"  leakage-controlled held-out      : {100*cov['heldout_split_overall']:.3f}%")
    for name, v in cov["heldout_real_text"].items():
        print(f"  held-out real text {name:14s} : {100*v:.3f}%")
    for t in cov["topk"]:
        print(f"  top-{t['k']:5d} ids ({100*t['token_share']:5.2f}% of real-text tokens): "
              f"{100*t['coverage']:6.2f}% covered")
