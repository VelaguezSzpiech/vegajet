#!/usr/bin/env python3
"""Piece #4 of the 100x Fast Loop: Parallel 64-Variant Python Autotuner.

1. Generates Cartesian #define variants from a JSON grid (up to 64+ variants).
2. Compiles all variants in parallel on CPU cores via hipcc --genco (zero CMake!).
3. Filters ALL variants offline through tools/vj_strict_gate.py (0 spills, VGPR, ISA audit).
4. Sweeps all surviving .hsaco files inside ONE single Card-0/1/2 gpuq invocation (~10s total)
   and saves the sorted leaderboard + best.hsaco + best_config.json.
"""
import argparse
import concurrent.futures
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path("/srv/dev/projects/m5n-fast")
COMPILE_SH = Path("/srv/dev-bulk/builds/m5n/fast/fast_lab/compile_hsaco.sh")


def parse_gate(txt: str):
    vgpr, lds, text_b, x4w = 999, 0, 0, 0.0
    for line in txt.splitlines():
        m = re.match(r"^\S+\s+(\d+)\s+\d+\s+(\d+)\s+\d+\s+(\d+)\s+\d+\s+\d+\s+\d+\s+PASS", line.strip())
        if m:
            vgpr = max(0 if vgpr == 999 else vgpr, int(m.group(1)))
            lds = max(lds, int(m.group(2)))
            text_b = max(text_b, int(m.group(3)))
        ma = re.match(r"^\S+\s+\d+\s+\d+\s+\d+\s+\d+\s+([\d.]+)\s+\d+\s+[\d.]+\s+\d+\s+OK", line.strip())
        if ma:
            x4w = max(x4w, float(ma.group(1)))
    return {"vgpr": vgpr, "lds": lds, "text": text_b, "x4_per_wait": x4w}


def compile_one(idx: int, macros: dict, src: Path, work_dir: Path, max_vgpr: int, kernarg_map: str, extra_flags: list):
    vid = f"v{idx:03d}"
    hsaco = work_dir / f"{vid}.hsaco"
    dflags = [f"-D{k}={v}" for k, v in macros.items()] + list(extra_flags)
    cmd = [str(COMPILE_SH), str(src), str(hsaco), "--max-vgpr", str(max_vgpr)]
    if kernarg_map:
        cmd += ["--kernarg-map", kernarg_map]
    cmd += ["--"] + dflags
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    ms = round((time.monotonic() - t0) * 1000.0, 1)
    out = p.stdout + "\n" + p.stderr
    if p.returncode != 0:
        if hsaco.exists():
            hsaco.unlink()
        return {
            "id": vid,
            "macros": macros,
            "ok": False,
            "compile_ms": ms,
            "error": out.strip().splitlines()[-1] if out.strip() else f"rc={p.returncode}",
        }
    g = parse_gate(out)
    return {"id": vid, "macros": macros, "ok": True, "hsaco": str(hsaco), "compile_ms": ms, **g}


def parse_metric(line: str):
    us, gbs, sp, parity = None, None, None, "unknown"
    m_us = re.findall(r"(?:cand|v\d+|kernel|us)=([\d.]+)\s*us", line)
    if m_us:
        us = float(m_us[-1])
    else:
        m_any = re.findall(r"([\d.]+)\s*us", line)
        if m_any:
            us = float(m_any[-1])
    m_gbs = re.search(r"([\d.]+)\s*GB/s", line)
    if m_gbs:
        gbs = float(m_gbs.group(1))
    m_sp = re.search(r"speedup=([\d.]+)x", line)
    if m_sp:
        sp = float(m_sp.group(1))
    m_par = re.search(r"parity=(\S+)", line)
    if m_par:
        parity = m_par.group(1)
    return us, gbs, sp, parity


def sweep_card(card: int, items: list, bench_bin: str, bench_args_tpl: str):
    """Run ALL surviving variants for this card inside ONE single gpuq invocation (~10s total!)."""
    if not items:
        return {}
    lines = []
    for it in items:
        args_str = bench_args_tpl.replace("{hsaco}", it["hsaco"]).replace("{id}", it["id"])
        lines.append(f'echo "===VARIANT:{it["id"]}==="; "{bench_bin}" {args_str}')
    script = "\n".join(lines)
    env = dict(os.environ, HOME="$HOME", VJ_ALLOW_GPU="1")
    cmd = ["gpuq", "run", "--cards", str(card), "--max-sec", "90", "--", "bash", "-c", script]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=110, env=env)
    out = p.stdout + "\n" + p.stderr
    results = {}
    cur = None
    buf = []
    for ln in out.splitlines():
        m = re.match(r"^===VARIANT:(v\d+)===$", ln.strip())
        if m:
            if cur:
                results[cur] = "\n".join(buf)
            cur = m.group(1)
            buf = []
        elif cur:
            buf.append(ln)
    if cur:
        results[cur] = "\n".join(buf)
    return results


def offline_self_test():
    tmp = Path(tempfile.mkdtemp(prefix="autotune_test_", dir="/srv/dev-bulk/builds/m5n/fast/fast_lab"))
    try:
        good_hip = tmp / "tiny_vec.hip"
        good_hip.write_text(
            '#include <hip/hip_runtime.h>\n'
            '#ifndef UNROLL_N\n#define UNROLL_N 1\n#endif\n'
            'extern "C" __global__ void tiny_vec(const float* __restrict__ a, float* __restrict__ b, int n) {\n'
            '  int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
            '  float acc = 0.0f;\n'
            '  #pragma unroll UNROLL_N\n'
            '  for (int k = 0; k < 4; ++k) if (i + k < n) acc += a[i + k];\n'
            '  if (i < n) b[i] = acc;\n'
            '}\n'
        )
        bad_hip = tmp / "bad_vec.hip"
        bad_hip.write_text(
            '#include <hip/hip_runtime.h>\n'
            'extern "C" __global__ void bad_vec(float* b) {\n'
            '  asm volatile("buffer_load_dword v0, off, s[0:3], 0\\ns_waitcnt vmcnt(1)" ::: "memory");\n'
            '  b[threadIdx.x] = 1.0f;\n'
            '}\n'
        )
        combos = [{"UNROLL_N": v} for v in (1, 2, 4)]
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(compile_one, i, m, good_hip, tmp, 40, "", []) for i, m in enumerate(combos)]
            futs.append(ex.submit(compile_one, 99, {}, bad_hip, tmp, 40, "", []))
            res = [f.result() for f in futs]
        wall = round(time.monotonic() - t0, 2)
        passed = [r for r in res if r["ok"]]
        failed = [r for r in res if not r["ok"]]
        assert len(passed) == 3 and len(failed) == 1, f"expected 3 pass / 1 fail, got {len(passed)}/{len(failed)}: {res}"
        print(f"[autotune_hsaco --offline-test] PASS: 4 parallel variants in {wall}s (3 survivors, 1 bad-ISA rejected)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="HIP template source file")
    ap.add_argument("--grid", help="JSON file or inline JSON dict of macro -> [values]")
    ap.add_argument("--max-variants", type=int, default=64)
    ap.add_argument("--max-vgpr", type=int, default=40)
    ap.add_argument("--kernarg-map", default="")
    ap.add_argument("--hipcc-flag", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--work-dir", default="/srv/dev-bulk/builds/m5n/fast/fast_lab/autotune_out")
    ap.add_argument("--bench-bin", default="")
    ap.add_argument("--bench-args", default="{hsaco}")
    ap.add_argument("--cards", default="0")
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--offline-test", action="store_true")
    args = ap.parse_args()
    if not (args.offline_only or args.offline_test): ap.error("Only offline CPU compilation in this lane copy")

    if args.offline_test:
        offline_self_test()
        return

    src = Path(args.src)
    grid = json.loads(Path(args.grid).read_text()) if Path(args.grid).exists() else json.loads(args.grid)
    keys = list(grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))][: args.max_variants]

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [
            ex.submit(compile_one, i, m, src, work_dir, args.max_vgpr, args.kernarg_map, args.hipcc_flag)
            for i, m in enumerate(combos)
        ]
        compiled = [f.result() for f in futs]
    t_comp = round(time.monotonic() - t0, 2)
    survivors = [c for c in compiled if c["ok"]]
    print(f"[autotune] Compiled {len(combos)} variants in {t_comp}s -> {len(survivors)} gate survivors")

    if not args.offline_only and args.bench_bin and survivors:
        cards = [int(c) for c in args.cards.split(",") if c.strip()]
        buckets = {c: [] for c in cards}
        for i, s in enumerate(survivors):
            buckets[cards[i % len(cards)]].append(s)
        t1 = time.monotonic()
        raw_outs = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as ex:
            futs = [ex.submit(sweep_card, c, buckets[c], args.bench_bin, args.bench_args) for c in cards]
            for f in futs:
                raw_outs.update(f.result())
        t_sw = round(time.monotonic() - t1, 2)
        for s in survivors:
            txt = raw_outs.get(s["id"], "")
            us, gbs, sp, par = parse_metric(txt)
            s.update({"us": us, "gbs": gbs, "speedup": sp, "parity": par})
        survivors.sort(key=lambda x: x["us"] if x.get("us") is not None else 1e9)
        print(f"[autotune] Swept {len(survivors)} survivors across cards={cards} in {t_sw}s")
    else:
        survivors.sort(key=lambda x: (x["vgpr"], -x["x4_per_wait"], x["text"]))

    print("\n=== TOP SURVIVORS ===")
    for rank, s in enumerate(survivors[:10], 1):
        print(
            f"#{rank:2d} {s['id']} VGPR={s['vgpr']:2d} LDS={s['lds']:5d} x4/w={s['x4_per_wait']:.2f} "
            f"us={s.get('us')} gbs={s.get('gbs')} sp={s.get('speedup')} par={s.get('parity')} | {s['macros']}"
        )

    (work_dir / "autotune_results.json").write_text(json.dumps({"compiled": compiled, "survivors": survivors}, indent=2) + "\n")
    if survivors:
        best = survivors[0]
        shutil.copy2(best["hsaco"], work_dir / "best.hsaco")
        (work_dir / "best_config.json").write_text(json.dumps(best, indent=2) + "\n")
        print(f"[autotune] Best saved to {work_dir / 'best.hsaco'}")


if __name__ == "__main__":
    main()
