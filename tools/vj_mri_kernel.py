#!/usr/bin/env python3
"""VegaJet Kernel MRI: hardware-counter / occupancy stall report for ONE kernel on ONE MI50 (gfx906).

Two collection backends, chosen automatically from the binary's dynamic dependencies:

  rocprofv3  binary links libhsa-runtime64 / libamdhip64 (HIP/HSA app). Per-dispatch PMC in several passes
             (one rocprofv3 run per pass; a pass that does not fit the gfx906 counter blocks is split and retried).
             Derived metrics are taken from rocprofv3 itself (counter_defs.yaml gfx906 formulas).
  kfd        VegaJet raw-KFD binaries (bench_op_ling, vegajet, ...): they never call the HSA runtime, so rocprofv3 /
             rocprof-compute see ZERO dispatches. Instead: sysfs sampling of the card's gpu_busy_percent /
             mem_busy_percent / current sclk+mclk DPM level / power, plus the binary's own us= / BW= lines.

Both add the offline ISA facts of the kernel's .hsaco (vj_strict_gate.py: VGPR/SGPR/LDS/scratch/spills/.text/
flat_ops) and the gfx906 theoretical occupancy derived from them.

gfx906 limits that are reported as "n/a" instead of being invented:
  * L1 (TCP) hit rate     - no TCP hit/miss counters exist for gfx906 in ROCm 6.4 counter_defs.yaml.
  * achieved occupancy    - no SQ_LEVEL_WAVES / SQ_ACCUM_PREV_HIRES on gfx906; theoretical occupancy is given.
  * PC sampling           - gfx90a+ only.
  * rocprof-compute       - installed but its Python deps (pandas, dash, ...) are missing on this box.

GPU access rule: a real run must be the foreground payload of `gpuq run` (this script never calls gpuq):
  gpuq run --cards 1 --wait 30 --max-sec 120 --purpose kernel-mri -- \\
      python3 /tmp/vj-opus-mri/vj_mri_kernel.py --out /tmp/vj-mri-run -- \\
      $EXP/build/bench_op_ling --case kq_down --iters 3000
Offline (no GPU):  --static-only --case kq_down      |   --dry-run -- CMD   |   --from-rocprof DIR   |
                   --from-log bench.log [--samples samples.csv]
"""
import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
EXP = os.path.join(ROOT, "build", "gpu-gfx906")
GATE_PY = os.path.join(ROOT, "tools", "vj_strict_gate.py")
MI50 = {"cu": 60, "se": 4, "simd_per_cu": 4, "max_waves_simd": 10, "vgpr_per_simd_lane": 256, "sgpr_per_simd": 800,
        "lds_per_cu": 65536, "hbm_peak_gbs": 1024.0, "wave": 64}
# physical gpuq card id -> PCI BDF (GPUQ_CARDS / VJ_GPU_DEVICES are physical ids). The local rig's map is
# supplied by the operator through VJ_CARD0_BDF / VJ_CARD1_BDF / VJ_CARD2_BDF (or discovered from sysfs),
# never hard-coded in a published tree.
CARD_BDF = {i: os.environ.get(f"VJ_CARD{i}_BDF", "") for i in range(3)}

# bench_op_ling --case -> (hsaco, kernel symbol, workgroup size)  (src/tests/bench_op_ling.cpp)
BENCH_CASES = {
    "kq_gu":    ("vj_ling_kq_moe.hsaco", "vj_ling_kq_gu_1212", 64),
    "kq_gu_q8": ("vj_ling_kq_moe.hsaco", "vj_ling_kq_gu_q8_1212", 256),
    "kq_down":  ("vj_ling_kq_moe.hsaco", "vj_ling_kq_down_12", 256),
    "router":   ("vj_vm_group_router.hsaco", "vj_ling_group_router_top8_kernel", 512),
    "kda":      ("vj_vm_kda.hsaco", "vj_kda_recur_chunk_kernel", 1024),
}

# rocprofv3 passes (derived metrics + the raw instruction mix). Each pass stays inside one counter-block budget.
PASSES = [
    ["GPUBusy", "Wavefronts", "VALUBusy", "VALUUtilization"],
    ["L2CacheHit"],
    ["FETCH_SIZE"],
    ["WRITE_SIZE"],
    ["MemUnitStalled", "MemUnitBusy"],
    ["ALUStalledByLDS", "LDSBankConflict"],
    ["WriteUnitStalled"],
    ["SQ_INSTS_VALU", "SQ_INSTS_SALU", "SQ_INSTS_LDS", "SQ_INSTS_FLAT", "SQ_INSTS_VMEM_RD", "SQ_INSTS_VMEM_WR"],
]


# ----------------------------------------------------------------------------------------------------------- helpers
def log(msg):
    print(f"[vj-mri] {msg}", file=sys.stderr, flush=True)


def load_gate(path):
    if not os.path.exists(path):
        return None
    spec = importlib.util.spec_from_file_location("vj_strict_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def binary_backend(cmd):
    """'rocprofv3' when the program links the HSA runtime / HIP, else 'kfd' (VegaJet raw KFD)."""
    exe = cmd[0]
    if not os.path.isabs(exe):
        exe = subprocess.run(["bash", "-c", f"command -v {shlex.quote(exe)}"], capture_output=True, text=True).stdout.strip() or exe
    if exe.endswith(".py") or os.path.basename(exe).startswith("python"):
        return "kfd", f"{os.path.basename(exe)}: interpreter, assuming VegaJet raw KFD"
    try:
        out = subprocess.run(["readelf", "-d", exe], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "kfd", f"{exe}: unreadable ELF, assuming raw KFD"
    libs = re.findall(r"Shared library: \[([^\]]+)\]", out)
    hsa = [l for l in libs if l.startswith(("libhsa-runtime64", "libamdhip64"))]
    if hsa:
        return "rocprofv3", f"{os.path.basename(exe)} links {', '.join(hsa)}"
    return "kfd", f"{os.path.basename(exe)} links no HSA/HIP runtime (raw KFD AQL): rocprofv3 would see 0 dispatches"


def bench_case(cmd):
    if not any("bench_op_ling" in c for c in cmd):
        return None, None
    case, hdir = "all", os.path.join(EXP, "hsaco")
    for i, a in enumerate(cmd):
        if a == "--case" and i + 1 < len(cmd):
            case = cmd[i + 1]
        if a == "--hsaco-dir" and i + 1 < len(cmd):
            hdir = cmd[i + 1]
    return case, hdir


def ensure_bench_iters(cmd, iters):
    """Sysfs busy%% needs >= ~1 s of steady load; raise bench_op_ling's default 100 iterations."""
    if any("bench_op_ling" in c for c in cmd) and "--iters" not in cmd and iters > 0:
        return cmd + ["--iters", str(iters)], True
    return cmd, False


# ------------------------------------------------------------------------------------------------------ static ISA
def theoretical_occupancy(vgpr, sgpr, lds, wg):
    lim = {"cap": MI50["max_waves_simd"]}
    if vgpr > 0:
        lim["vgpr"] = MI50["vgpr_per_simd_lane"] // (math.ceil(vgpr / 4) * 4)
    if sgpr > 0:
        lim["sgpr"] = min(MI50["max_waves_simd"], MI50["sgpr_per_simd"] // (math.ceil(sgpr / 16) * 16))  # .sgpr_count already includes VCC/XNACK
    waves_per_wg = max(1, math.ceil(wg / MI50["wave"])) if wg else 1
    if lds > 0:
        wgs_cu = MI50["lds_per_cu"] // lds
        lim["lds"] = (wgs_cu * waves_per_wg) // MI50["simd_per_cu"] if wgs_cu else 0
    w = min(lim.values())
    # whole workgroups only: waves/CU must be a multiple of waves_per_wg
    wgs = (w * MI50["simd_per_cu"]) // waves_per_wg
    w_eff = min(w, (wgs * waves_per_wg) / MI50["simd_per_cu"]) if wgs else 0
    limiter = min(lim, key=lambda k: (lim[k], k != "cap"))
    return {"waves_per_simd": round(w_eff, 2), "occupancy_pct": round(100.0 * w_eff / MI50["max_waves_simd"], 1),
            "limiter": limiter, "limits": lim, "waves_per_wg": waves_per_wg}


def static_facts(gate, hsaco, kernel_re, wg):
    if not hsaco or not os.path.exists(hsaco):
        return {"error": f"hsaco not found: {hsaco}"}
    if gate is None:
        return {"error": f"vj_strict_gate.py not found at {GATE_PY}"}
    try:
        ks = gate.parse_amdhsa_notes(hsaco)
        dis = gate.scan_disasm(hsaco)
    except Exception as e:  # noqa: BLE001 - report, never crash the MRI
        return {"error": f"gate failed: {e}"}
    rx = re.compile(kernel_re) if kernel_re else None
    sel = [k for k in ks if (rx.search(k["name"]) if rx else True)]
    if not sel:
        return {"error": f"no kernel matching {kernel_re!r} in {hsaco} ({', '.join(k['name'] for k in ks)[:200]})"}
    k = sel[0]
    d = dis.get(k["name"], {"flat": 0, "mul_u32": 0})
    f = {"hsaco": hsaco, "kernel": k["name"], "vgpr": k["vgpr"], "sgpr": k["sgpr"], "lds": k["lds"],
         "scratch": k["scratch"], "vgpr_spill": k["vgpr_spill"], "sgpr_spill": k["sgpr_spill"], "text": k.get("text", 0),
         "flat_ops": d["flat"], "v_mul_lo_u32": d["mul_u32"], "wg": wg,
         "also_matched": [x["name"] for x in sel[1:]][:5]}
    f["occupancy"] = theoretical_occupancy(k["vgpr"], k["sgpr"], k["lds"], wg or 256)
    viol = []
    if k["scratch"] or k["vgpr_spill"] or k["sgpr_spill"]:
        viol.append(f"SPILL scratch={k['scratch']}B vgpr_spill={k['vgpr_spill']} sgpr_spill={k['sgpr_spill']}")
    if d["flat"]:
        viol.append(f"flat_ops={d['flat']}")
    if k.get("text", 0) >= 24576:
        viol.append(f".text={k['text']}B>=24576 (I-cache)")
    if k["vgpr"] > 48:
        viol.append(f"vgpr={k['vgpr']}>48")
    f["gate_violations"] = viol
    return f


# ------------------------------------------------------------------------------------------------- kfd backend: sysfs
def drm_node(bdf):
    for c in sorted(glob.glob("/sys/class/drm/card[0-9]*")):
        if re.search(r"card\d+$", c) and os.path.basename(os.path.realpath(os.path.join(c, "device"))) == bdf:
            return os.path.join(c, "device")
    return None


def _read(path):
    try:
        with open(path) as fh:
            return fh.read()
    except OSError:
        return None


def _dpm(path):
    """(current MHz, max MHz, level index, n levels) from pp_dpm_sclk/mclk."""
    t = _read(path)
    if not t:
        return None
    lv = re.findall(r"^(\d+):\s*(\d+)Mhz\s*(\*?)", t, re.M)
    if not lv:
        return None
    cur = [x for x in lv if x[2]]
    mx = max(int(x[1]) for x in lv)
    return (int(cur[0][1]) if cur else None, mx, int(cur[0][0]) if cur else None, len(lv))


class SysfsSampler(threading.Thread):
    def __init__(self, dev, period_ms, csv_path):
        super().__init__(daemon=True)
        self.dev, self.period, self.rows, self.stop_ev, self.csv_path = dev, period_ms / 1000.0, [], threading.Event(), csv_path
        hw = glob.glob(os.path.join(dev, "hwmon", "hwmon*"))
        self.hwmon = hw[0] if hw else None

    def run(self):
        t0 = time.monotonic()
        while not self.stop_ev.is_set():
            r = {"t": round(time.monotonic() - t0, 4)}
            for k in ("gpu_busy_percent", "mem_busy_percent"):
                v = _read(os.path.join(self.dev, k))
                r[k] = int(v) if v and v.strip().isdigit() else None
            s, m = _dpm(os.path.join(self.dev, "pp_dpm_sclk")), _dpm(os.path.join(self.dev, "pp_dpm_mclk"))
            r["sclk"], r["sclk_max"] = (s[0], s[1]) if s else (None, None)
            r["mclk"], r["mclk_max"] = (m[0], m[1]) if m else (None, None)
            if self.hwmon:
                p = _read(os.path.join(self.hwmon, "power1_average"))
                t = _read(os.path.join(self.hwmon, "temp2_input")) or _read(os.path.join(self.hwmon, "temp1_input"))
                r["power_w"] = round(int(p) / 1e6, 1) if p and p.strip().isdigit() else None
                r["temp_c"] = round(int(t) / 1000, 1) if t and t.strip().isdigit() else None
            self.rows.append(r)
            self.stop_ev.wait(self.period)
        if self.rows:
            with open(self.csv_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(self.rows[0].keys()))
                w.writeheader()
                w.writerows(self.rows)


def summarize_samples(rows):
    if not rows:
        return {"n": 0}

    def num(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    busy = [num(r.get("gpu_busy_percent")) for r in rows]
    active = [i for i, b in enumerate(busy) if b is not None and b >= 5]  # drop launch / teardown idle tail
    use = [rows[i] for i in active] or rows

    def col(k):
        return [x for x in (num(r.get(k)) for r in use) if x is not None]

    out = {"n": len(rows), "n_active": len(active)}
    for k in ("gpu_busy_percent", "mem_busy_percent", "sclk", "mclk", "power_w", "temp_c"):
        v = col(k)
        if v:
            out[k] = round(statistics.mean(v), 1)
    smax = col("sclk_max")
    if smax and "sclk" in out:
        out["sclk_ratio"] = round(out["sclk"] / max(smax), 3)
    mmax = col("mclk_max")
    if mmax and "mclk" in out:
        out["mclk_ratio"] = round(out["mclk"] / max(mmax), 3)
    return out


BENCH_RE = re.compile(r"\[bench_op_ling\]\s+(\S+)\s+us=\s*([\d.]+)(?:\s+BW=\s*([\d.]+)\s*GB/s)?(.*)")


def parse_bench(text):
    out = []
    for m in BENCH_RE.finditer(text):
        out.append({"name": m.group(1), "us": float(m.group(2)), "bw_gbs": float(m.group(3)) if m.group(3) else None,
                    "extra": m.group(4).strip()})
    return out


# -------------------------------------------------------------------------------------------- rocprofv3 backend
def rocprof_cmd(pmc, outdir, cmd, kernel_re):
    c = ["rocprofv3", "--kernel-trace", "--pmc", *pmc, "--output-format", "csv", "-d", outdir, "-o", "mri", "-T"]
    if kernel_re:
        c += ["--kernel-include-regex", kernel_re]
    return c + ["--"] + cmd


def run_rocprof(cmd, out, kernel_re, timeout):
    done = []
    queue = [list(p) for p in PASSES]
    i = 0
    while queue:
        pmc = queue.pop(0)
        d = os.path.join(out, f"pass{i:02d}_{'_'.join(pmc)[:40]}")
        i += 1
        os.makedirs(d, exist_ok=True)
        c = rocprof_cmd(pmc, d, cmd, kernel_re)
        log("rocprofv3 pass: " + " ".join(pmc))
        r = subprocess.run(c, capture_output=True, text=True, timeout=timeout)
        with open(os.path.join(d, "rocprofv3.log"), "w") as fh:
            fh.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
        if r.returncode != 0 and len(pmc) > 1:
            log(f"  pass failed (rc={r.returncode}); splitting into single-metric passes")
            queue = [[m] for m in pmc] + queue
            continue
        if r.returncode != 0:
            log(f"  metric {pmc[0]} unavailable (rc={r.returncode}); see {d}/rocprofv3.log")
        done.append((pmc, d, r.returncode, r.stdout))
    return done


def parse_rocprof_dir(root, kernel_re):
    """Mean per-dispatch value of every counter for the selected kernel, plus mean duration and resources."""
    rx = re.compile(kernel_re) if kernel_re else None
    vals, dur, res, names = {}, [], {}, {}
    for f in glob.glob(os.path.join(root, "**", "*counter_collection.csv"), recursive=True):
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                kn = row.get("Kernel_Name", "")
                if rx and not rx.search(kn):
                    continue
                names[kn] = names.get(kn, 0) + 1
                try:
                    vals.setdefault(row["Counter_Name"], []).append(float(row["Counter_Value"]))
                except (KeyError, ValueError):
                    pass
                for k_csv, k in (("VGPR_Count", "vgpr"), ("Arch_VGPR_Count", "vgpr"), ("SGPR_Count", "sgpr"),
                                 ("LDS_Block_Size", "lds"), ("Scratch_Size", "scratch"), ("Workgroup_Size", "wg"),
                                 ("Grid_Size", "grid")):
                    if row.get(k_csv) not in (None, ""):
                        try:
                            res[k] = int(float(row[k_csv]))
                        except ValueError:
                            pass
    for f in glob.glob(os.path.join(root, "**", "*kernel_trace.csv"), recursive=True):
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                kn = row.get("Kernel_Name", "")
                if rx and not rx.search(kn):
                    continue
                try:
                    dur.append(float(row["End_Timestamp"]) - float(row["Start_Timestamp"]))
                except (KeyError, ValueError):
                    pass
    m = {k: statistics.mean(v) for k, v in vals.items() if v}
    out = {"counters": {k: round(v, 4) for k, v in m.items()}, "kernels_seen": names, "resources": res,
           "dispatches": len(dur)}
    if dur:
        dur.sort()
        out["dur_ns_median"] = dur[len(dur) // 2]
        ns = out["dur_ns_median"]
        if "FETCH_SIZE" in m and ns > 0:
            out["hbm_read_gbs"] = round(m["FETCH_SIZE"] * 1024.0 / ns, 1)
        if "WRITE_SIZE" in m and ns > 0:
            out["hbm_write_gbs"] = round(m["WRITE_SIZE"] * 1024.0 / ns, 1)
    return out


# ------------------------------------------------------------------------------------------------------- diagnosis
def diagnose(r):
    """Ordered rules -> (top bottleneck, evidence, next action)."""
    st, c, s = r.get("static", {}), r.get("counters", {}), r.get("sysfs", {})
    occ = st.get("occupancy", {})
    peak = MI50["hbm_peak_gbs"]
    rd, wr = r.get("hbm_read_gbs"), r.get("hbm_write_gbs")
    bw = (rd or 0) + (wr or 0) if rd is not None else r.get("bench_bw_gbs")
    bw_pct = 100.0 * bw / peak if bw else None
    rules = []
    if st.get("scratch") or st.get("vgpr_spill") or st.get("sgpr_spill"):
        rules.append(("SPILL", f"scratch={st.get('scratch')}B vgpr_spill={st.get('vgpr_spill')}",
                      "remove spills first: specialise decoder / cut live ranges (gfx906-mi50-isa skill)"))
    if st.get("flat_ops"):
        rules.append(("FLAT_OPS", f"flat_ops={st['flat_ops']}", "use global_/buffer_ loads (AS1) - flat costs LDS+VMEM counters"))
    if st.get("text", 0) >= 24576:
        rules.append(("ICACHE", f".text={st['text']}B", "split/specialise kernel below 24 KB"))
    throttle = None
    if s.get("sclk_ratio") is not None and s["sclk_ratio"] < 0.9:
        throttle = ("CLOCK_THROTTLED", f"sclk {s.get('sclk')} MHz = {100*s['sclk_ratio']:.0f}% of max, {s.get('temp_c')} C, {s.get('power_w')} W",
                      "check power cap / thermals / perf level before trusting timings")
        if s["sclk_ratio"] < 0.75:  # severe: explains everything else -> first; mild DPM dip -> secondary finding
            rules.append(throttle)
    if bw_pct is not None and bw_pct >= 70:
        rules.append(("HBM_BOUND", f"{bw:.0f} GB/s = {bw_pct:.0f}% of {peak:.0f}", "at roofline: cut bytes (format, fusion, reuse)"))
    if c.get("MemUnitStalled", 0) >= 30:
        lat = occ.get("waves_per_simd", 10) <= 4
        rules.append(("VMEM_STALL" + ("_LOW_OCC" if lat else ""), f"MemUnitStalled={c['MemUnitStalled']:.0f}% occ={occ.get('waves_per_simd')} w/SIMD",
                      "raise occupancy (VGPR<=40 -> 6 waves) / more loads in flight" if lat else "coalesce / widen loads, prefetch"))
    if c.get("ALUStalledByLDS", 0) >= 20 or c.get("LDSBankConflict", 0) >= 10:
        rules.append(("LDS_STALL", f"ALUStalledByLDS={c.get('ALUStalledByLDS', 0):.0f}% bank_conflict={c.get('LDSBankConflict', 0):.0f}%",
                      "pad LDS rows / swizzle; DPP or ds_swizzle instead of LDS reduction"))
    if c.get("WriteUnitStalled", 0) >= 20:
        rules.append(("WRITE_STALL", f"WriteUnitStalled={c['WriteUnitStalled']:.0f}%", "fewer/larger stores, non-temporal for streams"))
    if c.get("VALUBusy", 0) >= 70:
        rules.append(("VALU_BOUND", f"VALUBusy={c['VALUBusy']:.0f}% util={c.get('VALUUtilization', 0):.0f}%",
                      "cut ALU per byte: dp4a/sdot, hoist dequant constants"))
    busy = c.get("GPUBusy", s.get("gpu_busy_percent"))
    if busy is not None and busy < 50:
        rules.append(("GPU_IDLE", f"GPU busy={busy:.0f}%", "host/launch bound: batch dispatches, check doorbell/wait loop"))
    wf = c.get("Wavefronts")
    if wf is not None and wf < MI50["cu"] * MI50["simd_per_cu"]:
        rules.append(("UNDERFILLED_GRID", f"{wf:.0f} waves < {MI50['cu']*MI50['simd_per_cu']} SIMDs", "split K / more WGs per row block"))
    if c.get("L2CacheHit") is not None and c["L2CacheHit"] < 50 and (bw_pct or 0) < 50:
        rules.append(("POOR_L2_LOCALITY", f"L2 hit={c['L2CacheHit']:.0f}% at {bw_pct or 0:.0f}% BW", "tile for reuse / reorder expert rows"))
    if s.get("mem_busy_percent") is not None and s.get("mem_busy_percent") >= 70 and not any(x[0] == "HBM_BOUND" for x in rules):
        rules.append(("HBM_BUSY", f"mem_busy={s['mem_busy_percent']:.0f}%", "memory controller saturated: cut bytes"))
    if occ and occ.get("waves_per_simd", 10) <= 2 and not any(x[0].startswith("VMEM") for x in rules):
        rules.append(("LOW_OCCUPANCY", f"{occ['waves_per_simd']} waves/SIMD limited by {occ['limiter']}",
                      "latency hiding is poor: reduce " + occ["limiter"]))
    if throttle and throttle not in rules:
        rules.append(throttle)
    if not rules and r.get("backend") == "static":
        rules.append(("NO_RUNTIME_DATA", "static ISA gate clean", "run the live MRI under gpuq for timing/stall data"))
    if not rules:
        rules.append(("LATENCY_BOUND", f"BW {bw_pct or 0:.0f}% peak, no unit saturated", "more memory-level parallelism (unroll loads, more waves)"))
    return rules


# ------------------------------------------------------------------------------------------------------- reporting
def fmt(v, unit="", nd=1):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}{unit}" if isinstance(v, float) else f"{v}{unit}"


def render_md(r):
    st, c, s, occ = r.get("static", {}), r.get("counters", {}), r.get("sysfs", {}), r.get("static", {}).get("occupancy", {})
    rules = r["diagnosis"]
    top = rules[0]
    rd = r.get("hbm_read_gbs")
    wr = r.get("hbm_write_gbs")
    bw_line = (f"read {fmt(rd)} / write {fmt(wr)} GB/s (counters)" if rd is not None else
               f"{fmt(r.get('bench_bw_gbs'))} GB/s (bench-reported R+W), mem_busy {fmt(s.get('mem_busy_percent'), '%')}")
    lines = [
        f"## Kernel MRI - `{st.get('kernel') or r.get('kernel_filter') or '?'}` on card {r.get('card')} ({r.get('bdf')}) - backend `{r['backend']}`",
        f"- **Top bottleneck: {top[0]}** - {top[1]} -> {top[2]}",
        f"- Time: {fmt(r.get('kernel_us'), ' us', 2)} per dispatch ({r.get('time_source', 'n/a')})",
        f"- HBM2: {bw_line}; peak {MI50['hbm_peak_gbs']:.0f} GB/s -> {fmt(r.get('bw_pct_peak'), '%')}",
        f"- L2 hit: {fmt(c.get('L2CacheHit'), '%')} | L1 (TCP) hit: n/a (no gfx906 TCP hit counters)",
        f"- VMEM stall {fmt(c.get('MemUnitStalled'), '%')} (busy {fmt(c.get('MemUnitBusy'), '%')}) | VALU busy {fmt(c.get('VALUBusy'), '%')} "
        f"(util {fmt(c.get('VALUUtilization'), '%')}) | LDS stall {fmt(c.get('ALUStalledByLDS'), '%')} | write stall {fmt(c.get('WriteUnitStalled'), '%')}",
        f"- GPU busy {fmt(c.get('GPUBusy', s.get('gpu_busy_percent')), '%')} | sclk {fmt(s.get('sclk'), ' MHz', 0)} ({fmt(s.get('sclk_ratio'), '', 2)} of max) "
        f"| mclk {fmt(s.get('mclk'), ' MHz', 0)} | {fmt(s.get('power_w'), ' W')} {fmt(s.get('temp_c'), ' C')}",
        f"- Occupancy: theoretical {fmt(occ.get('waves_per_simd'))}/10 waves/SIMD ({fmt(occ.get('occupancy_pct'), '%')}, limiter {occ.get('limiter', 'n/a')}); achieved n/a on gfx906"
        + (f"; waves launched {fmt(c.get('Wavefronts'), '', 0)}" if c.get("Wavefronts") is not None else ""),
        f"- ISA: VGPR {st.get('vgpr', 'n/a')} SGPR {st.get('sgpr', 'n/a')} LDS {st.get('lds', 'n/a')} B scratch {st.get('scratch', 'n/a')} B "
        f"spill v/s {st.get('vgpr_spill', 'n/a')}/{st.get('sgpr_spill', 'n/a')} .text {st.get('text', 'n/a')} B flat_ops {st.get('flat_ops', 'n/a')}",
        f"- Gate: {'; '.join(st.get('gate_violations') or []) or ('PASS' if 'vgpr' in st else st.get('error', 'n/a'))}",
        f"- Other findings: {'; '.join(f'{x[0]} ({x[1]})' for x in rules[1:4]) or 'none'}",
        f"- Confidence: {r.get('confidence', 'n/a')}",
        f"- Artifacts: `{r.get('out')}` (mri_kernel.json, cmd.log{', samples.csv' if r['backend'] == 'kfd' else ', pass*/'})",
    ]
    return "\n".join(lines) + "\n"


def finalize(r, out):
    bw = None
    if r.get("hbm_read_gbs") is not None:
        bw = r["hbm_read_gbs"] + (r.get("hbm_write_gbs") or 0)
    elif r.get("bench_bw_gbs") is not None:
        bw = r["bench_bw_gbs"]
    r["bw_pct_peak"] = round(100.0 * bw / MI50["hbm_peak_gbs"], 1) if bw else None
    r["diagnosis"] = diagnose(r)
    r["top_bottleneck"] = r["diagnosis"][0][0]
    md = render_md(r)
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "mri_kernel.json"), "w") as fh:
            json.dump(r, fh, indent=1, default=str)
        with open(os.path.join(out, "mri_kernel.md"), "w") as fh:
            fh.write(md)
    print(json.dumps({k: r.get(k) for k in ("backend", "card", "bdf", "top_bottleneck", "kernel_us", "bw_pct_peak", "confidence")}))
    print(md, end="")


def pick_bench_row(rows, sym, case):
    if not rows:
        return None
    for row in rows:
        if sym and (row["name"] in sym or sym in row["name"]):
            return row
    for row in rows:
        if case and case in row["name"]:
            return row
    return rows[0] if len(rows) == 1 else None


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- binary args... (single-GPU workload)")
    ap.add_argument("--backend", choices=["auto", "rocprofv3", "kfd"], default="auto")
    ap.add_argument("--card", type=int, default=None, help="physical card id (default: first of GPUQ_CARDS / VJ_GPU_DEVICES, else 0)")
    ap.add_argument("--hsaco", help="code object for the static ISA facts (auto for bench_op_ling --case)")
    ap.add_argument("--kernel", help="kernel-name regex (auto for bench_op_ling --case)")
    ap.add_argument("--case", help="bench_op_ling case for --static-only")
    ap.add_argument("--wg", type=int, help="workgroup size for occupancy (auto for bench_op_ling)")
    ap.add_argument("--out", default=None, help="output dir (default /tmp/vj-mri-kernel-<ts>)")
    ap.add_argument("--sample-ms", type=float, default=10.0, help="sysfs sampling period (kfd backend)")
    ap.add_argument("--bench-iters", type=int, default=20000, help="--iters injected into bench_op_ling when absent (0 = no)")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--gate", default=GATE_PY, help="path of vj_strict_gate.py")
    ap.add_argument("--static-only", action="store_true", help="offline: ISA + theoretical occupancy only, no GPU")
    ap.add_argument("--dry-run", action="store_true", help="print the collection plan, run nothing")
    ap.add_argument("--from-rocprof", help="offline: analyse an existing rocprofv3 output dir")
    ap.add_argument("--from-log", help="offline: analyse an existing bench_op_ling log")
    ap.add_argument("--samples", help="offline: samples.csv from an earlier kfd-backend run (with --from-log)")
    ap.add_argument("--no-gpuq-check", action="store_true", help="allow a live run without GPUQ_CARDS in the env")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd

    phys = os.environ.get("GPUQ_CARDS") or os.environ.get("VJ_GPU_DEVICES") or ""
    ids = [int(x) for x in re.findall(r"\d+", phys)]
    card = a.card if a.card is not None else (ids[0] if ids else 0)
    bdf = CARD_BDF.get(card, "?")
    out = a.out or f"/tmp/vj-mri-kernel-{time.strftime('%Y%m%d-%H%M%S')}"

    case, hdir = bench_case(cmd) if cmd else (a.case, os.path.join(EXP, "hsaco"))
    case = a.case or case
    hsaco, kre, wg = a.hsaco, a.kernel, a.wg
    if case in BENCH_CASES:
        f, sym, w = BENCH_CASES[case]
        hsaco = hsaco or os.path.join(hdir or os.path.join(EXP, "hsaco"), f)
        kre = kre or ("^" + re.escape(sym) + "$")
        wg = wg or w
    elif case == "all" and not kre:
        log("bench_op_ling --case all runs 5 kernels: pass --case <one> (or --kernel REGEX) for a single-kernel MRI")
    sym = kre.strip("^$").replace("\\", "") if kre else None

    gate = load_gate(a.gate)
    r = {"card": card, "bdf": bdf, "kernel_filter": kre, "case": case, "out": out, "cmd": cmd,
         "static": static_facts(gate, hsaco, kre, wg) if hsaco else {"error": "no --hsaco given"}}

    # ---- offline modes
    if a.static_only:
        r["backend"] = "static"
        r["confidence"] = "static ISA only (no runtime data)"
        return finalize(r, out)
    if a.from_rocprof:
        r["backend"] = "rocprofv3"
        p = parse_rocprof_dir(a.from_rocprof, kre)
        r.update({"counters": p["counters"], "kernels_seen": p["kernels_seen"], "dispatches": p["dispatches"],
                  "hbm_read_gbs": p.get("hbm_read_gbs"), "hbm_write_gbs": p.get("hbm_write_gbs"), "resources": p["resources"]})
        if p.get("dur_ns_median"):
            r["kernel_us"], r["time_source"] = p["dur_ns_median"] / 1000.0, "rocprofv3 kernel-trace median"
        r["confidence"] = f"per-dispatch HW counters over {p['dispatches']} dispatches" if p["dispatches"] else "LOW: no matching dispatches"
        return finalize(r, out)
    if a.from_log:
        r["backend"] = "kfd"
        text = open(a.from_log, errors="replace").read()
        row = pick_bench_row(parse_bench(text), sym, case)
        if row:
            r["kernel_us"], r["bench_bw_gbs"], r["time_source"] = row["us"], row["bw_gbs"], "bench_op_ling us="
        if a.samples and os.path.exists(a.samples):
            with open(a.samples, newline="") as fh:
                r["sysfs"] = summarize_samples(list(csv.DictReader(fh)))
        r["confidence"] = "offline replay of a kfd-backend run"
        return finalize(r, out)

    if not cmd:
        ap.error("give -- CMD, or one of --static-only / --from-rocprof / --from-log")
    backend, why = binary_backend(cmd)
    if a.backend != "auto":
        if a.backend == "rocprofv3" and backend == "kfd":
            log(f"WARNING forcing rocprofv3 on a raw-KFD binary: {why}")
        backend, why = a.backend, f"forced ({why})"
    r["backend"], r["backend_reason"] = backend, why
    cmd2, injected = ensure_bench_iters(cmd, a.bench_iters if backend == "kfd" else 0)
    r["cmd"] = cmd2
    dev = drm_node(bdf)

    if a.dry_run:
        print(f"backend: {backend}  ({why})")
        print(f"card {card} -> {bdf} -> sysfs {dev}")
        print(f"static: {json.dumps({k: r['static'].get(k) for k in ('kernel', 'vgpr', 'scratch', 'flat_ops', 'occupancy', 'error')}, default=str)}")
        if backend == "rocprofv3":
            for p in PASSES:
                print("  " + " ".join(shlex.quote(x) for x in rocprof_cmd(p, f"{out}/passNN", cmd2, kre)))
        else:
            print(f"  sample {dev}/{{gpu_busy_percent,mem_busy_percent,pp_dpm_sclk,pp_dpm_mclk}} every {a.sample_ms} ms while running:")
            print("  " + " ".join(shlex.quote(x) for x in cmd2) + ("   (--iters injected)" if injected else ""))
        return 0

    if not (os.environ.get("GPUQ_CARDS") or os.environ.get("VJ_GPU_DEVICES")) and not a.no_gpuq_check:
        log("refusing a live GPU run outside `gpuq run` (GPUQ_CARDS unset). Wrap me: gpuq run --cards N ... -- python3 vj_mri_kernel.py ...")
        return 3
    os.makedirs(out, exist_ok=True)

    if backend == "rocprofv3":
        passes = run_rocprof(cmd2, out, kre, a.timeout)
        with open(os.path.join(out, "cmd.log"), "w") as fh:
            for pmc, d, rc, so in passes:
                fh.write(f"# pass {' '.join(pmc)} rc={rc}\n{so}\n")
        p = parse_rocprof_dir(out, kre)
        r.update({"counters": p["counters"], "kernels_seen": p["kernels_seen"], "dispatches": p["dispatches"],
                  "hbm_read_gbs": p.get("hbm_read_gbs"), "hbm_write_gbs": p.get("hbm_write_gbs"), "resources": p["resources"],
                  "failed_metrics": [m for pmc, _, rc, _ in passes if rc for m in pmc]})
        if p.get("dur_ns_median"):
            r["kernel_us"], r["time_source"] = p["dur_ns_median"] / 1000.0, "rocprofv3 kernel-trace median"
        r["confidence"] = (f"per-dispatch HW counters, {p['dispatches']} dispatches" if p["dispatches"]
                           else "LOW: rocprofv3 captured no matching dispatch (raw-KFD binary or wrong --kernel)")
        return finalize(r, out)

    # ---- kfd backend
    sampler = None
    if dev:
        sampler = SysfsSampler(dev, a.sample_ms, os.path.join(out, "samples.csv"))
        sampler.start()
    else:
        log(f"no drm sysfs node for {bdf}; continuing without busy/clock samples")
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd2, capture_output=True, text=True, timeout=a.timeout)
        rc, text = p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, text = -9, (e.stdout or "") + (e.stderr or "") if isinstance(e.stdout, str) else "timeout"
    wall = time.monotonic() - t0
    if sampler:
        sampler.stop_ev.set()
        sampler.join()
    with open(os.path.join(out, "cmd.log"), "w") as fh:
        fh.write(text)
    sys.stderr.write(text[-4000:])
    rows = parse_bench(text)
    row = pick_bench_row(rows, sym, case)
    r.update({"rc": rc, "wall_s": round(wall, 3), "bench_rows": rows})
    if row:
        r["kernel_us"], r["bench_bw_gbs"], r["time_source"] = row["us"], row["bw_gbs"], "bench_op_ling us= (host-timed loop)"
    r["sysfs"] = summarize_samples(sampler.rows if sampler else [])
    n = r["sysfs"].get("n_active", 0)
    r["confidence"] = ("MEDIUM: device-level sysfs averages (no per-unit stall counters on the raw-KFD path)" if n >= 20
                       else f"LOW: only {n} active sysfs samples - raise --iters / --bench-iters")
    if rc != 0:
        r["confidence"] += f"; workload rc={rc}"
    return finalize(r, out)


if __name__ == "__main__":
    sys.exit(main() or 0)
