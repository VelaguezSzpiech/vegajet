#!/usr/bin/env python3
"""Build report.md and summary.json from scan.csv (offline, no model access)."""
import csv, json, os, statistics
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "scan.csv"), newline="")))
for r in rows:
    for k in ("layer", "nelems", "q8_bytes", "w4_bytes"):
        r[k] = int(r[k])
    for k in ("cosine", "rel_l2", "rmse_ratio"):
        r[k] = float(r[k])
    r["pass"] = r["pass_0_995"] == "1"

n = len(rows)
passed = [r for r in rows if r["pass"]]
failed = [r for r in rows if not r["pass"]]
tot_elems = sum(r["nelems"] for r in rows)
tot_q8 = sum(r["q8_bytes"] for r in rows)
tot_w4 = sum(r["w4_bytes"] for r in rows)
pass_q8 = sum(r["q8_bytes"] for r in passed)
pass_w4 = sum(r["w4_bytes"] for r in passed)
fail_q8 = sum(r["q8_bytes"] for r in failed)
fail_w4 = sum(r["w4_bytes"] for r in failed)
hybrid = pass_w4 + fail_q8
cosines = sorted(r["cosine"] for r in rows)

def pct(a, b):
    return 100.0 * a / b if b else 0.0

by_proj = defaultdict(list)
for r in rows:
    by_proj[r["projection"]].append(r)

proj_stats = {}
for p, rs in sorted(by_proj.items()):
    cs = [r["cosine"] for r in rs]
    proj_stats[p] = {
        "count": len(rs),
        "pass": sum(r["pass"] for r in rs),
        "fail": sum(not r["pass"] for r in rs),
        "cos_min": min(cs),
        "cos_max": max(cs),
        "cos_mean": sum(cs) / len(cs),
        "q8_bytes": sum(r["q8_bytes"] for r in rs),
        "w4_bytes": sum(r["w4_bytes"] for r in rs),
        "hybrid_bytes": sum((r["w4_bytes"] if r["pass"] else r["q8_bytes"]) for r in rs),
    }

summary = {
    "source_gguf": "/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf",
    "base": "60b8abcc652fc5c7455b4640245aedd48ed9beef",
    "method": "Q8_0 dequantized per-32 block -> symmetric signed W4 (round-to-nearest-even, scale fp16) -> double-precision weight cosine",
    "threshold": 0.995,
    "q8_tensors": n,
    "q8_tensors_pass": len(passed),
    "q8_tensors_fail": len(failed),
    "total_elements": tot_elems,
    "total_q8_bytes": tot_q8,
    "total_w4_bytes_all": tot_w4,
    "pass_q8_bytes": pass_q8,
    "pass_w4_bytes": pass_w4,
    "fail_q8_bytes": fail_q8,
    "fail_w4_bytes": fail_w4,
    "hybrid_pass_w4_fail_q8_bytes": hybrid,
    "savings_all_w4_bytes": tot_q8 - tot_w4,
    "savings_hybrid_bytes": tot_q8 - hybrid,
    "cos_min": cosines[0],
    "cos_p10": cosines[int(0.1 * (n - 1))],
    "cos_median": statistics.median(cosines),
    "cos_max": cosines[-1],
    "w4_bytes_per_block32": 18,
    "q8_bytes_per_block32": 34,
    "projection_stats": proj_stats,
    "failed_tensors": [
        {
            "layer": r["layer"],
            "projection": r["projection"],
            "tensor": r["tensor"],
            "dims": r["dims"],
            "nelems": r["nelems"],
            "q8_bytes": r["q8_bytes"],
            "w4_bytes": r["w4_bytes"],
            "cosine": r["cosine"],
            "rel_l2": r["rel_l2"],
        }
        for r in sorted(failed, key=lambda r: r["cosine"])
    ],
}
json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=2)

L = []
A = L.append
A("# Q8_0 -> signed W4 weight sensitivity scan (dense/Q8 projections)")
A("")
A("Offline CPU run. No GPU, GPUQ, Pi, live service changes, model copies, or commits.")
A("Base commit: `60b8abcc652fc5c7455b4640245aedd48ed9beef`.")
A("Folder: `/srv/dev-bulk/builds/m5n/release/work/goal130/dense`.")
A("")
A("## Scope")
A("")
A("- Source: `%s` read through a read-only `mmap`." % summary["source_gguf"])
A("- Scanned every `Q8_0` tensor in the GGUF: **%d tensors**, %s elements, %s bytes on disk." %
  (n, f"{tot_elems:,}", f"{tot_q8:,}"))
A("- Skipped all F32 tensors: router (`ffn_gate_inp.weight`), `indexer.proj.weight`, norms, biases, SSM scalars/conv1d, hyper-connection scalars, and other non-Q8 parameters.")
A("- Skipped the 58 MXFP4 expert tensors (`blk.*.ffn_up_exps.weight`, `blk.*.ffn_down_exps.weight`); they are already 4-bit MXFP4, not Q8_0. Their `(nelems, 3)` shapes and type 39 were verified against the file bounds.")
A("- `token_embd.weight` and `output.weight` are reported separately as global (layer `-1`) Q8 tensors; all per-layer rows carry their `blk.N` layer index and projection name.")
A("- This is a **weight-space** cosine between the dequantized Q8_0 weights and the reconstructed signed-W4 weights. It is not an activation- or output-cosine scan.")
A("")
A("## Methodology")
A("")
A("GGUF `Q8_0` stores a block of 32 weights as a little-endian IEEE fp16 scale `d` followed by 32 signed int8 values `q`. The exact dequantized source weight is `w_j = d * q_j`.")
A("")
A("For each 32-weight block (the GGUF native block, no cross-block pairing):")
A("")
A("1. `maxabs = max_j |q_j|`. For an all-zero block, W4 is zero and contributes nothing to any sum.")
A("2. Signed W4 code: `r_j = clamp(round_nearest_even(q_j * 7 / maxabs), -7, 7)` (symmetric signed 4-bit range `[-7, 7]`).")
A("3. W4 scale: `d4 = fp16(d * maxabs / 7)`, stored as IEEE fp16 (round-to-nearest-even).")
A("4. Reconstructed weight: `w4_j = d4 * r_j` (so W4 is a 32-weight group with fp16 scale and 4-bit signed codes).")
A("5. Accumulate in C++ `double`: `dot += w_j*w4_j`, `n1 += w_j^2`, `n2 += w4_j^2`, `err2 += (w_j-w4_j)^2`.")
A("6. `cosine = dot / sqrt(n1*n2)` (1.0 for an all-zero tensor; 0.0 if only one side is zero). `rel_l2 = sqrt(err2/n1)`.")
A("")
A("Storage model for W4 bytes: 32 codes packed two per byte = 16 bytes, plus a 2-byte fp16 group scale = **18 bytes per 32 weights = 4.5 bits/weight**. Q8_0 is **34 bytes per 32 weights = 8.5 bits/weight** (the actual GGUF block size). `w4_bytes` in the CSV uses the 18-byte block. The raw nibble payload alone would be 16 bytes/block (4.0 bits/weight), without the scale.")
A("")
A("Threshold decision: pass when `cosine >= 0.995`; all other tensors fail. No per-layer selection beyond that threshold is implied.")
A("")
A("## Results at threshold 0.995")
A("")
A("| Metric | Value |")
A("|---|---:|")
A("| Q8_0 tensors scanned | %d |" % n)
A("| Pass (cosine >= 0.995) | **%d / %d** (%.1f%%) |" % (len(passed), n, pct(len(passed), n)))
A("| Fail (cosine < 0.995) | **%d / %d** |" % (len(failed), n))
A("| Elements | %s |" % f"{tot_elems:,}")
A("| Total Q8_0 bytes (all scanned) | %s |" % f"{tot_q8:,}")
A("| All-W4 bytes (all scanned) | %s |" % f"{tot_w4:,}")
A("| Pass-set Q8 bytes | %s |" % f"{pass_q8:,}")
A("| Pass-set W4 bytes | %s |" % f"{pass_w4:,}")
A("| Fail-set Q8 bytes | %s |" % f"{fail_q8:,}")
A("| Fail-set W4 bytes (not used) | %s |" % f"{fail_w4:,}")
A("| Hybrid bytes: W4 for pass + Q8 for fail | **%s** |" % f"{hybrid:,}")
A("| Savings all-W4 vs Q8 | %s bytes (%.1f%%) |" % (f"{tot_q8-tot_w4:,}", pct(tot_q8-tot_w4, tot_q8)))
A("| Savings hybrid vs Q8 | %s bytes (%.1f%%) |" % (f"{tot_q8-hybrid:,}", pct(tot_q8-hybrid, tot_q8)))
A("| Cosine min / p10 / median / max | %.9f / %.9f / %.9f / %.9f |" % (cosines[0], cosines[int(0.1*(n-1))], statistics.median(cosines), cosines[-1]))
A("")
A("The narrow cosine spread (~0.9930 to ~0.9955) is expected for independent 32-weight block quantization: for roughly Gaussian blocks the max-to-RMS ratio is nearly constant, so the 4-bit quantization error relative to weight norm is nearly constant. The threshold split is therefore driven by small differences in block tails, not by a broad family-level gap.")
A("")
A("### Pass/fail by projection")
A("")
A("| Projection | Tensors | Pass | Fail | cos min | cos max | Q8 bytes | W4 bytes | Hybrid bytes (pass W4 + fail Q8) |")
A("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for p, s in sorted(proj_stats.items(), key=lambda kv: (kv[1]["fail"] == 0, kv[0])):
    A("| `%s` | %d | %d | %d | %.9f | %.9f | %d | %d | %d |" % (
        p, s["count"], s["pass"], s["fail"], s["cos_min"], s["cos_max"],
        s["q8_bytes"], s["w4_bytes"], s["hybrid_bytes"]))
A("")
A("### Failing tensors (33)")
A("")
A("| Layer | Projection | Tensor | Dims | Cosine | Q8 bytes | W4 bytes |")
A("|---:|---|---|---|---:|---:|---:|")
for r in sorted(failed, key=lambda r: r["cosine"]):
    A("| %d | `%s` | `%s` | %s | %.9f | %d | %d |" % (
        r["layer"], r["projection"], r["tensor"], r["dims"], r["cosine"], r["q8_bytes"], r["w4_bytes"]))
A("")
A("## Numerical tests")
A("")
A("1. **C++ unit self-test** (`./scan --selftest`): PASS. Checks IEEE fp16 encode/decode (zero, signed zero, powers of two, 65504, min subnormal/tie-to-even, exact 0x3555), a hand-computed Q8_0->W4 block (d=1, q=[4,-4,2,0,1,-1,3,-3], verifying codes, reconstructed sums and cosine), all-zero block handling, and saturation at int8 +/-127/-128. Result: `selftest PASS` (see `selftest.log`).")
A("2. **Independent Python/NumPy reference** (`python3 verify.py`): **21/21 PASS**. Parses the GGUF header independently, confirms all 1,075 tensor records, file size 55,182,847,168 bytes, exact data bounds for all 405 Q8_0 tensors, byte formulas `34`/`18` per 32-weight block, finite cosines in `[-1,1]`, and threshold flags. Recomputed W4 quantization and double-precision cosine from the mmap in NumPy for 7 real tensors (small and large: `blk.0.ssm_alpha`, `blk.0.ssm_beta`, `blk.7.indexer.attn_q_b`, `blk.7.attn_q`, `blk.7.ffn_up_shexp`, `blk.0.attn_output`, `blk.40.nextn.eh_proj`): small-tensor differences were 4.4e-16; the maximum difference over the large tensors was at the float64 accumulation-order level (about 5e-11) and passed a 1e-9 tolerance. See `verify.log`.")
A("3. **Mmap/bounds test**: tensor offsets are relative to the aligned data start (19,248,416 bytes); every tensor's declared byte range was checked to fit inside the mapped file, and the maximum tensor end equals the file size exactly.")
A("4. **Consistency tests**: all 405 Q8 rows are present once, pass flags match `cosine >= 0.995`, sums agree exactly with the C++ summary (Q8 5,343,141,888 B; all-W4 2,828,722,176 B; hybrid 2,934,558,720 B).")
A("")
A("## Files and reproduction")
A("")
A("- `scan.cpp` - C++17 mmap scanner and `--selftest`.")
A("- `scan` - compiled scanner (`g++ -O3 -march=native -std=c++17 -Wall -Wextra -o scan scan.cpp`).")
A("- `scan.csv` - all 405 per-layer/per-projection rows with `layer,projection,tensor,dims,nelems,q8_bytes,w4_bytes,cosine,pass_0_995,rel_l2,rmse_ratio`.")
A("- `summary.json` - machine-readable totals, projection stats and failing-tensor list.")
A("- `verify.py`, `verify.log` - independent NumPy verification (21/21 PASS).")
A("- `selftest.log`, `run.log`, `run.out` - self-test and full scan logs.")
A("- `make_report.py` - regenerates this report and `summary.json` from `scan.csv`.")
A("")
A("Commands run in this folder:")
A("")
A("```bash")
A("g++ -O3 -march=native -std=c++17 -Wall -Wextra -o scan scan.cpp")
A("./scan --selftest > selftest.log")
A("./scan /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf scan.csv > run.out 2> run.log")
A("python3 verify.py > verify.log 2>&1")
A("python3 make_report.py")
A("```")
A("")
A("The full scan took 35.6 s wall time on CPU with one thread; peak memory is the read-only mapping plus small fixed buffers (no model bytes are copied).")
A("")
A("## Full per-layer / per-projection table")
A("")
A("| Layer | Projection | Tensor | Dims | Elements | Q8 B | W4 B | Cosine | >=0.995 | rel L2 |")
A("|---:|---|---|---|---:|---:|---:|---:|:---:|---:|")
for r in sorted(rows, key=lambda r: (r["layer"], r["projection"], r["tensor"])):
    A("| %d | `%s` | `%s` | %s | %d | %d | %d | %.9f | %s | %.6f |" % (
        r["layer"], r["projection"], r["tensor"], r["dims"], r["nelems"],
        r["q8_bytes"], r["w4_bytes"], r["cosine"], "PASS" if r["pass"] else "FAIL", r["rel_l2"]))
A("")

open(os.path.join(HERE, "report.md"), "w").write("\n".join(L))
print("wrote report.md and summary.json")
