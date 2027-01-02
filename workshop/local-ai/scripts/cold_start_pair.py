#!/usr/bin/env python3
"""Run the F48 cold-start pair: no-draft vs MTP n3 at 68K, from equal temperatures.

Why: throttling is asymmetric and flatters the faster arm (findings-rollup F48). Our
+81 % MTP result at 68K came from two arms that were not started from the same thermal
state. This script enforces:

  * both arms start at the same junction temperature (default <= 36 C)
  * the order is recorded, and optionally alternated across invocations
  * per-arm start/end junction and edge are captured
  * the A/B verdict comes from scripts/ab_compare.py, exit code included

Usage:
  python3 scripts/cold_start_pair.py [--order mtp-first|nodraft-first] [--start-c 36]
                                     [--report results/f48-cold-start.md]
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HARNESS = ROOT / "scripts/mi50-flash-test.py"
AB = ROOT / "scripts/ab_compare.py"
RESYNTH = ROOT / "scripts/resynth_summary.py"
REQUEST = ROOT / "results/flash-20261108-68k.request.json"
PORT = 18110

NODRAFT_EXTRA = "--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0"
MTP_EXTRA = (
    "--moe-cache-mib 0 -ub 1024 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp "
    "-md $AI_MODELS/flash-next-drafts/mtp-Qwen3.8-Flash-Next-Q4_0.gguf "
    "-ncmoed 1 -devd ROCm0 --spec-draft-n-max 3"
)
# MTP at 68K sits ~14 MiB under the VRAM ceiling, so no arm may start until the
# previous arm's VRAM is actually released -- otherwise context init OOMs.
VRAM_FREE_MIB = 1024


def temps() -> tuple[float, float]:
    """Return (junction, edge) in Celsius, or (nan, nan) if unreadable."""
    out = subprocess.run(["rocm-smi", "--showtemp"], capture_output=True, text=True).stdout
    j = re.search(r"junction\) \(C\):\s*([\d.]+)", out)
    e = re.search(r"edge\) \(C\):\s*([\d.]+)", out)
    return (float(j.group(1)) if j else float("nan"),
            float(e.group(1)) if e else float("nan"))


def vram_free_mib() -> float:
    """VRAM currently in use on the MI50, in MiB (nan if unreadable)."""
    out = subprocess.run(["rocm-smi", "--showmeminfo", "vram"],
                         capture_output=True, text=True).stdout
    m = re.search(r"Total Used Memory \(B\): (\d+)", out)
    return int(m.group(1)) / 2**20 if m else float("nan")


def vram_free() -> bool:
    return vram_free_mib() < VRAM_FREE_MIB


def port_free() -> bool:
    out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True).stdout
    return f":{PORT} " not in out


def wait_for(label: str, pred, timeout_s: int, step_s: int = 10) -> bool:
    """Block until pred() is true or timeout. Single command, not tool-level polling."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(step_s)
    print(f"TIMEOUT waiting for {label} after {timeout_s}s")
    return False


def cool_to(target: float, timeout_s: int = 900) -> tuple[float, float]:
    wait_for(f"junction <= {target} C", lambda: temps()[0] <= target, timeout_s, step_s=15)
    return temps()


def run_arm(label: str, extra: str, start_j: float, start_e: float) -> dict:
    print(f"\n=== arm {label}: starting at junction {start_j:.0f} C / edge {start_e:.0f} C ===")
    cmd = [
        sys.executable, str(HARNESS), "--mode", "server", "--mixed",
        "--label", label, "--ncmoe", "6", "--split", "42,6", "--ctx", "73728",
        "--cap", "200", "--request", str(REQUEST), "--extra", extra,
    ]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dur = time.time() - t0
    j, e = temps()
    print(f"    finished in {dur/60:.1f} min, rc={r.returncode}, end junction {j:.0f} C / edge {e:.0f} C")
    if r.returncode != 0:
        print("    stderr tail:", (r.stderr or "")[-300:])
    # The harness names its artifacts results/flash-<stamp>-<label>.*
    cands = sorted(ROOT.glob(f"results/flash-*-{label}.summary.json"))
    if not cands:
        # The harness writes its summary as its final statement; a lost write
        # leaves a complete CSV with no summary. Rebuild it instead of throwing
        # away a valid measurement (this discarded the F48 MTP arm on 2026-11-08).
        csvs = sorted(ROOT.glob(f"results/flash-*-{label}.csv"))
        if csvs:
            logs = sorted(ROOT.glob(f"results/flash-*-{label}.log"))
            print(f"    summary.json missing; re-synthesizing from {csvs[-1].name}")
            synth = [sys.executable, str(RESYNTH), str(csvs[-1]), "--outcome", "completed"]
            if logs:
                synth += ["--log", str(logs[-1])]
            sr = subprocess.run(synth + ["--write"], capture_output=True, text=True)
            if sr.returncode != 0:
                print("    resynth failed:", (sr.stderr or "")[-300:])
            cands = sorted(ROOT.glob(f"results/flash-*-{label}.summary.json"))
    return {
        "label": label, "start_j": start_j, "start_e": start_e,
        "end_j": j, "end_e": e, "minutes": dur / 60, "rc": r.returncode,
        "base": str(cands[-1])[: -len(".summary.json")] if cands else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="nodraft-first",
                    choices=["nodraft-first", "mtp-first"])
    ap.add_argument("--start-c", type=float, default=36.0)
    ap.add_argument("--report", default="results/f48-cold-start.md")
    a = ap.parse_args()

    stamp = time.strftime("%H%M")
    order = ["coldstart-nodraft", "coldstart-mtp"] if a.order == "nodraft-first" \
        else ["coldstart-mtp", "coldstart-nodraft"]
    plan = {"coldstart-nodraft": NODRAFT_EXTRA, "coldstart-mtp": MTP_EXTRA}

    print(f"waiting for port {PORT} to be free ...")
    if not wait_for("port free", port_free, 1800):
        return 1

    arms = []
    for name in order:
        if not wait_for(f"VRAM < {VRAM_FREE_MIB} MiB in use", vram_free, 300, step_s=5):
            print(f"    WARNING: VRAM still {vram_free_mib():.0f} MiB in use after 300 s")
        sj, se = cool_to(a.start_c)
        label = f"f48-{stamp}-{name}"
        arms.append(run_arm(label, plan[name], sj, se))

    print("\n=== ordering ===")
    for x in arms:
        print(f"  {x['label']}: start {x['start_j']:.0f}/{x['start_e']:.0f} C "
              f"-> end {x['end_j']:.0f}/{x['end_e']:.0f} C, {x['minutes']:.1f} min")

    by = {x["label"].split("-")[-1]: x for x in arms}
    nod, mtp = by.get("nodraft"), by.get("mtp")
    if not (nod and mtp and nod["base"] and mtp["base"]):
        print("\nMISSING ARTIFACTS - cannot compare")
        return 1

    print("\n=== ab_compare (no-draft -> mtp) ===")
    r = subprocess.run([sys.executable, str(AB), nod["base"], mtp["base"]],
                       capture_output=True, text=True)
    print(r.stdout)
    print(f"EXIT CODE: {r.returncode}")

    drift = {
        "nodraft": (nod["end_j"] - nod["start_j"], nod["end_j"] - nod["start_j"]),
        "mtp": (mtp["end_j"] - mtp["start_j"], mtp["end_j"] - mtp["start_j"]),
    }
    print("\n=== thermal drift during each arm (junction) ===")
    for k, (dj, _) in drift.items():
        print(f"  {k}: +{dj:.0f} C over the arm, run {by[k]['minutes']:.1f} min")

    rep = ROOT / a.report
    rep.write_text(
        "# F48 cold-start pair — no-draft vs MTP n3 at 68K\n\n"
        f"Order: **{a.order}**; both arms started at junction <= {a.start_c:.0f} C.\n\n"
        "| arm | start j/e (C) | end j/e (C) | minutes |\n|---|---|---|---|\n"
        + "".join(
            f"| {x['label']} | {x['start_j']:.0f}/{x['start_e']:.0f} | "
            f"{x['end_j']:.0f}/{x['end_e']:.0f} | {x['minutes']:.1f} |\n"
            for x in arms
        )
        + f"\n## ab_compare verdict\n\n```\n{r.stdout.strip()}\n```\n\n"
        f"Exit code: **{r.returncode}**\n\n"
        "Thresholds: `ab_compare.py` returns 0 = B better past the 5 % bar, 1 = inside the bar, "
        "2 = B worse, 3 = input problem, 4 = **not admissible** (winner had more power or higher clocks).\n",
        encoding="utf-8",
    )
    print(f"\nreport written: {a.report}")
    return 0 if r.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
