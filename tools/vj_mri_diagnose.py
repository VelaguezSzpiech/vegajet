#!/usr/bin/env python3
"""VegaJet Failure-Diagnosis Bundle: one failed run -> one <=60-line DIAGNOSIS.md for a zero-context worker.

Inputs (all but the run log optional; everything is offline file parsing, no GPU):
  run_log                     the failed run's stderr/stdout log
  --ref-log LOG               a known-good run (parity digests / sweep token IDs are compared against it)
  --dump DIR [--dump DIR]     VJ_DUMP_LAYER dirs (manifest.tsv + L*_*.bin). Default: /tmp/vj_dump_layer0_*.
                              Two dirs -> first diverging buffer + element + byte offset (ref = the one named
                              ref/base/good/cpu/golden, or the first given). One dir -> first NaN/Inf/all-zero buffer.
  --mtp-log LOG               VJ_MTP_DBG=1 log (default: the run log, if it has [mtp_dbg] lines)
  --trace / --ref-trace F     VJ_VM_TRACE files (per-launch count/sum/abs/x0), first diverging launch
  --mri-kernel JSON           mri_kernel.json from vj_mri_kernel.py (top bottleneck is quoted)
  --skills GLOB               rule sources (default ~/.agents/skills/*/SKILL.md)
Extracts: (a) first diverging op + byte offset, (b) blk.42 MTP dispatch/op status + expert IDs, (c) sync_breakdown
top-5 ms buckets (+ VJ_RANK_MRI / step_profile / op_profile), (d) best-matching SKILL.md rules.
Output: DIAGNOSIS.md (<=60 lines) + diagnosis.json in --out (default /tmp/vj-mri-diag-<ts>).
"""
import argparse
import glob
import json
import math
import os
import re
import struct
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DESC_HPP = os.path.join(ROOT, "ops", "kernels", "vj_vm_desc.hpp")
SKILLS = "~/.agents/skills/*/SKILL.md"
MAX_LINES = 60
EXPERT_INDEXED = 1 << 15


# ------------------------------------------------------------------------------------------------- opcode table
def load_opcodes(path):
    """{int: name} parsed from `enum Opcode : uint32_t { A=1, ... }` (source of truth, never hard-coded)."""
    try:
        txt = open(path, errors="replace").read()
    except OSError:
        return {}
    m = re.search(r"enum\s+Opcode\s*:\s*uint32_t\s*\{(.*?)\};", txt, re.S)
    if not m:
        return {}
    body = re.sub(r"//[^\n]*", "", m.group(1))
    return {int(v): k for k, v in re.findall(r"(\w+)\s*=\s*(\d+)", body)}


# --------------------------------------------------------------------------------------------- run-log signals
RX = {
    "status": re.compile(r"kernel status (\d+) \(([^)]*)\)(.*)"),
    "rank_wait": re.compile(r"rank (\d+) status (\d+) first wait site (\d+) tag (\d+) expected (0x[0-9a-f]+) observed (0x[0-9a-f]+)"),
    "stalled": re.compile(r"launch (\d+)/(\d+) \(([^,]+), layer (-?\d+)\) rank (\d+)(?: stalled: ([^\n]*?))? status (\d+)"),
    "completion": re.compile(r"\[vegajet::kfd\] completion failed GPU (\d+) \(([^)]*)\)"),
    "attach": re.compile(r"(engine attachment failed: [^\n]+|upload_to_vram failed[^\n]*|Device::init failed[^\n]*)"),
    "fault": re.compile(r"(page fault|memory violation|GPU reset|VM fault|hang detected|ring \w+ timeout)[^\n]*", re.I),
    "sweep": re.compile(r"sweep run (\d+): ([^\n]*?)([\d.]+) ms/token, ([\d.]+) tok/s, spec=(\d+)/(\d+) mean_accept=([\d.]+)\)(.*)"),
    "sweep_ids": re.compile(r"sweep token IDs (\d+): ([\d ]+)"),
    "sweep_div": re.compile(r"sweep first divergence: ([^\n]+)"),
    "sweep_same": re.compile(r"sweep: (\d+)/(\d+) runs token-identical"),
    "mtp_ready": re.compile(r"embedded MTP rank-0 ready: (blk\.\d+) \(([^)]*)\)"),
    "mtp_disp": re.compile(r"\[mtp_dbg\] disp=(\d+)/(\d+) gx=(\d+) wg=(\d+) kb=(\d+) status=(\d+)"),
    "mtp_op": re.compile(r"^\s*op\[(\d+)\] opc=(\d+) rows=(\d+) cols=(\d+) flags=(0x[0-9a-f]+) aux0=(0x[0-9a-f]+) "
                         r"p0=(0x[0-9a-f]+) p1=(0x[0-9a-f]+) p2=(0x[0-9a-f]+) p3=(0x[0-9a-f]+) p4=(0x[0-9a-f]+)"),
    "mtp_ed": re.compile(r"^\s*ed: k=(\d+) exp=(\d+) ws=(\d+) ss=(\d+) ids_va=(0x[0-9a-f]+) ids=\[([\d,\s]*)\]"),
    "sync": re.compile(r"sync_breakdown pos=(\d+):(.*)"),
    "sync_item": re.compile(r"(\S+)\((\d+)x\)=([\d.]+)ms"),
    "parity": re.compile(r"\[vj-parity\] (\d+) (\d+) (\d+) (-?\d+) (\S+) (\d+) ([0-9a-f]{16})"),
    "rank_mri": re.compile(r"\[vj-rank-mri\] (step|verify|batch) pos=(\d+) wall=([\d.]+)ms gpu=([\d.]+)ms host=([\d.]+)ms(.*)"),
    "rank_mri_sum": re.compile(r"\[vj-rank-mri\] summary (\w+) steps=(\d+) mean wall=([\d.]+)ms gpu=([\d.]+)ms host=([\d.]+)ms tail=([\d.]+)ms slowest:(.*)"),
    "step_profile": re.compile(r"step_profile pos=(\d+) prep=([\d.]+)ms gpu=([\d.]+)ms down=([\d.]+)ms total=([\d.]+)ms"),
    "op_profile": re.compile(r"op_profile\(ms\) pos=(\d+):(.*)"),
    "error": re.compile(r"(?i)\b(error|fatal|abort|assert(?:ion)? failed|segmentation fault|terminate called)\b[^\n]*"),
}


def read(path):
    with open(path, errors="replace") as fh:
        return fh.read()


def parse_log(text):
    s = {"status": [], "rank_wait": [], "stalled": [], "completion": [], "attach": [], "fault": [], "sweep": [],
         "sweep_ids": {}, "sweep_div": [], "sweep_same": None, "mtp_ready": None, "sync": [], "parity": [],
         "rank_mri": [], "rank_mri_sum": [], "step_profile": [], "op_profile": [], "errors": []}
    for ln, line in enumerate(text.splitlines(), 1):
        if (m := RX["status"].search(line)):
            s["status"].append({"line": ln, "code": int(m.group(1)), "what": m.group(2)})
            s["rank_wait"] += [{"rank": int(a), "status": int(b), "site": int(c), "tag": int(d), "expected": e, "observed": f}
                               for a, b, c, d, e, f in RX["rank_wait"].findall(line)]
        if (m := RX["stalled"].search(line)):
            s["stalled"].append({"line": ln, "launch": int(m.group(1)), "of": int(m.group(2)), "symbol": m.group(3),
                                 "layer": int(m.group(4)), "rank": int(m.group(5)), "why": m.group(6), "status": int(m.group(7))})
        if (m := RX["completion"].search(line)):
            s["completion"].append({"line": ln, "gpu": int(m.group(1)), "state": m.group(2)})
        if (m := RX["attach"].search(line)):
            s["attach"].append({"line": ln, "text": m.group(1)[:200]})
        if (m := RX["fault"].search(line)) and "PASS" not in line:
            s["fault"].append({"line": ln, "text": m.group(0)[:200]})
        if (m := RX["sweep"].search(line)):
            s["sweep"].append({"run": int(m.group(1)), "ms_tok": float(m.group(3)), "tok_s": float(m.group(4)),
                               "spec": f"{m.group(5)}/{m.group(6)}", "accept": float(m.group(7)), "tail": m.group(8).strip(", ")})
        if (m := RX["sweep_ids"].search(line)):
            s["sweep_ids"][int(m.group(1))] = [int(x) for x in m.group(2).split()]
        if (m := RX["sweep_div"].search(line)):
            s["sweep_div"].append(m.group(1)[:200])
        if (m := RX["sweep_same"].search(line)):
            s["sweep_same"] = (int(m.group(1)), int(m.group(2)))
        if (m := RX["mtp_ready"].search(line)):
            s["mtp_ready"] = {"block": m.group(1), "info": m.group(2)}
        if (m := RX["sync"].search(line)):
            items = [(k, int(n), float(ms)) for k, n, ms in RX["sync_item"].findall(m.group(2))]
            s["sync"].append({"pos": int(m.group(1)), "items": items})
        if (m := RX["parity"].search(line)):
            s["parity"].append(tuple(int(x) if i < 4 else x for i, x in enumerate(m.groups()[:5])) + (int(m.group(6)), m.group(7)))
        if (m := RX["rank_mri"].search(line)):
            s["rank_mri"].append({"tag": m.group(1), "pos": int(m.group(2)), "wall": float(m.group(3)),
                                  "gpu": float(m.group(4)), "host": float(m.group(5)), "rest": m.group(6)})
        if (m := RX["rank_mri_sum"].search(line)):
            s["rank_mri_sum"].append(line.split("] ", 1)[1].strip())
        if (m := RX["step_profile"].search(line)):
            s["step_profile"].append(tuple(float(x) for x in m.groups()))
        if (m := RX["op_profile"].search(line)):
            s["op_profile"].append((int(m.group(1)), m.group(2).strip()))
        if (m := RX["error"].search(line)) and len(s["errors"]) < 50:
            s["errors"].append({"line": ln, "text": line.strip()[:200]})
    return s


# ---------------------------------------------------------------------------------------------------- MTP debug
def parse_mtp(text, opnames):
    disp, ops, eds, cur_fail = [], [], [], None
    for line in text.splitlines():
        if (m := RX["mtp_disp"].search(line)):
            d = dict(zip(("disp", "n", "gx", "wg", "kb", "status"), map(int, m.groups())))
            disp.append(d)
            cur_fail = d if d["status"] else cur_fail
            continue
        if (m := RX["mtp_op"].search(line)):
            g = m.groups()
            ops.append({"i": int(g[0]), "opc": int(g[1]), "rows": int(g[2]), "cols": int(g[3]), "flags": int(g[4], 16),
                        "aux0": int(g[5], 16), "p": [int(x, 16) for x in g[6:11]], "ed": None})
            continue
        if (m := RX["mtp_ed"].search(line)) and ops:
            ids = [int(x) for x in m.group(6).replace(" ", "").split(",") if x]
            ops[-1]["ed"] = {"k": int(m.group(1)), "exp": int(m.group(2)), "ids": ids, "ids_va": m.group(5)}
            eds.append(ops[-1])
    if not disp:
        return None
    out = {"dispatches": len(disp), "of": disp[0]["n"], "fail": cur_fail, "ops": len(ops), "findings": [], "hist": "",
           "experts": []}
    fail_first = next((d for d in disp if d["status"]), None)
    out["fail"] = fail_first
    # opcode histogram in program order (run-length), unknown opcodes, null operands, expert-id range
    rl = []
    for o in ops:
        nm = opnames.get(o["opc"], f"UNKNOWN({o['opc']})")
        if rl and rl[-1][0] == nm:
            rl[-1][1] += 1
        else:
            rl.append([nm, 1])
        if o["opc"] not in opnames:
            out["findings"].append(f"op[{o['i']}] opc={o['opc']} is not in enum Opcode -> status 1 'unknown descriptor'")
        if nm not in ("GridBarrier", "ReduceArgmax", "LatentAttention", "PagedKvStore") and o["p"][0] == 0 and o["rows"]:
            out["findings"].append(f"op[{o['i']}] {nm} rows={o['rows']} has p0=0 (null input)")
        if o["flags"] & EXPERT_INDEXED and not o["ed"]:
            out.setdefault("notes", []).append(o["i"])
        if o["ed"]:
            ids, exp = o["ed"]["ids"], o["ed"]["exp"]
            bad = [x for x in ids if x >= exp]
            dup = sorted({x for x in ids if ids.count(x) > 1})
            out["experts"].append(f"op[{o['i']}] {nm} k={o['ed']['k']} exp={exp} ids={ids}"
                                  + (f" OUT-OF-RANGE {bad}" if bad else "") + (f" DUP {dup}" if dup else ""))
            if bad:
                out["findings"].append(f"op[{o['i']}] expert ids {bad} >= exp={exp}")
    out["hist"] = " > ".join(f"{n}x{c}" if c > 1 else n for n, c in rl)
    return out


# ------------------------------------------------------------------------------------------------------- dumps
def load_manifest(d):
    rows = []
    try:
        with open(os.path.join(d, "manifest.tsv")) as fh:
            fh.readline()
            for k, line in enumerate(fh):
                p = line.rstrip("\n").split("\t")
                if len(p) >= 7:
                    rows.append({"order": k, "launch": int(p[0]), "pi": int(p[1]), "layer": int(p[2]), "symbol": p[3],
                                 "buf": p[4], "bytes": int(p[5]), "file": os.path.join(d, p[6])})
    except OSError:
        pass
    return rows


def norm_buf(b):
    return re.sub(r"\d+$", "", b.lstrip("$")) if b.startswith("$") else b


def first_diff(fa, fb, tol):
    a, b = open(fa, "rb").read(), open(fb, "rb").read()
    r = {"size_ref": len(a), "size_cand": len(b), "byte_off": -1, "elem": -1, "ref": None, "cand": None, "max_abs": 0.0,
         "nan_cand": 0, "n_bad": 0}
    n = min(len(a), len(b))
    if a[:n] == b[:n] and len(a) == len(b):
        return r
    r["byte_off"] = next((i for i in range(n) if a[i] != b[i]), n)
    if n % 4 == 0 and n:
        va, vb = struct.unpack(f"<{n // 4}f", a[:n]), struct.unpack(f"<{n // 4}f", b[:n])
        for i, (x, y) in enumerate(zip(va, vb)):
            if not math.isfinite(y):
                r["nan_cand"] += 1
            d = abs(x - y) if math.isfinite(x) and math.isfinite(y) else float("inf")
            if d > tol * max(1.0, abs(x)):
                r["n_bad"] += 1
                if r["elem"] < 0:
                    r["elem"], r["ref"], r["cand"] = i, x, y
            if d > r["max_abs"]:
                r["max_abs"] = d
    return r


def health(f):
    b = open(f, "rb").read()
    if not b:
        return "empty"
    if len(b) % 4 == 0:
        v = struct.unpack(f"<{len(b) // 4}f", b)
        bad = sum(1 for x in v if not math.isfinite(x))
        if bad:
            first = next(i for i, x in enumerate(v) if not math.isfinite(x))
            return f"{bad} NaN/Inf, first elem {first} (byte {first * 4})"
    if not any(b):
        return "all-zero"
    return None


def pick_ref(dirs):
    for i, d in enumerate(dirs):
        if re.search(r"(ref|base|good|cpu|golden|gold)", os.path.basename(d), re.I):
            return dirs[i], [x for x in dirs if x != dirs[i]]
    return dirs[0], dirs[1:]


def diff_dumps(dirs, tol):
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "manifest.tsv"))]
    if not dirs:
        return None
    if len(dirs) == 1:
        rows = load_manifest(dirs[0])
        for r in sorted(rows, key=lambda x: (x["launch"], x["order"])):
            h = health(r["file"]) if os.path.exists(r["file"]) else "missing file"
            if h:
                return {"mode": "single", "dir": dirs[0], "first_bad": r, "why": h, "n": len(rows)}
        return {"mode": "single", "dir": dirs[0], "first_bad": None, "n": len(rows)}
    ref, cands = pick_ref(dirs)
    cand = cands[0]
    ma, mb = load_manifest(ref), load_manifest(cand)
    ga, gb, gbn = {}, {}, {}
    for r in sorted(ma, key=lambda x: (x["launch"], x["order"])):
        ga.setdefault(r["buf"], []).append(r)
    for r in sorted(mb, key=lambda x: (x["launch"], x["order"])):
        gb.setdefault(r["buf"], []).append(r)
        gbn.setdefault(norm_buf(r["buf"]), []).append(r)
    res = {"mode": "pair", "ref": ref, "cand": cand, "n_ref": len(ma), "n_cand": len(mb), "compared": 0, "first": None,
           "unmatched": [], "ok": [], "multi": [], "carrier": []}

    def clean(d):
        return d["byte_off"] < 0 or (d["elem"] < 0 and d["size_ref"] == d["size_cand"] and not d["nan_cand"])

    # Each ref buffer's versions (a buffer rewritten by several launches, e.g. _res / $x) must appear IN ORDER among
    # the cand versions within tolerance: launch schedules differ between paths (VM vs straight), values must not.
    # The first ref version (in ref execution order) with no matching cand version is the divergence.
    divs = []
    for buf, rows_a in ga.items():
        rows_b = gb.get(buf) or gbn.get(norm_buf(buf)) or []
        if not rows_b:
            res["unmatched"].append(buf)
            continue
        if len(rows_a) > 1 or len(rows_b) > 1:
            res["multi"].append(f"{buf}:{len(rows_a)}/{len(rows_b)}")
        j = 0
        for ra in rows_a:
            if not os.path.exists(ra["file"]):
                continue
            best, hit = None, False
            for jj in range(j, len(rows_b)):
                if not os.path.exists(rows_b[jj]["file"]):
                    continue
                d = first_diff(ra["file"], rows_b[jj]["file"], tol)
                res["compared"] += 1
                if clean(d):
                    j, hit = jj + 1, True
                    break
                if best is None or d["max_abs"] < best[0]["max_abs"]:
                    best = (d, rows_b[jj])
            if not hit:  # renamed carrier (e.g. VM `_res` vs straight `$res2`): same values under another name
                for rb in mb:
                    if rb["bytes"] == ra["bytes"] and rb["buf"] != buf and os.path.exists(rb["file"]):
                        if clean(first_diff(ra["file"], rb["file"], tol)):
                            hit = True
                            res["carrier"].append(f"{buf}@L{ra['launch']}={rb['buf']}@L{rb['launch']}")
                            break
                if hit:
                    res["ok"].append(f"{buf}@L{ra['launch']}")
                    continue
                k = rows_a.index(ra)
                if len(rows_a) == len(rows_b) and os.path.exists(rows_b[k]["file"]):  # same schedule: same-index peer
                    best = (first_diff(ra["file"], rows_b[k]["file"], tol), rows_b[k])
                if best:
                    divs.append({"ref_row": ra, "cand_row": best[1], "versions": f"{len(rows_a)}/{len(rows_b)}", **best[0]})
                break
            res["ok"].append(f"{buf}@L{ra['launch']}")
    if divs:
        res["first"] = min(divs, key=lambda x: (x["ref_row"]["launch"], x["ref_row"]["order"]))
        f = res["first"]
        # passthrough / stale detector: the cand output equals an EARLIER ref value -> the op wrote nothing new
        for ra in sorted(ma, key=lambda x: (x["launch"], x["order"])):
            if (ra["launch"], ra["order"]) >= (f["ref_row"]["launch"], f["ref_row"]["order"]):
                break
            if ra["bytes"] == f["cand_row"]["bytes"] and os.path.exists(ra["file"]) and os.path.exists(f["cand_row"]["file"]):
                if clean(first_diff(ra["file"], f["cand_row"]["file"], tol)):
                    f["stale_of"] = f"{ra['buf']}@L{ra['launch']} ({ra['symbol']})"
                    break
        res["also_diverging"] = sorted({f"{x['ref_row']['buf']}@L{x['ref_row']['launch']}" for x in divs} -
                                       {f"{res['first']['ref_row']['buf']}@L{res['first']['ref_row']['launch']}"})
    return res


# ------------------------------------------------------------------------------------------------ parity/trace
def diff_parity(run, ref):
    if not run or not ref:
        return None
    rk = {(p[0], p[1], p[2]): p for p in ref}
    alt = {}
    for p in ref:
        alt.setdefault((p[0], p[3], p[2], p[4]), []).append(p)
    seen = {}
    for p in run:
        q = rk.get((p[0], p[1], p[2]))
        if q is None or q[4] != p[4]:  # different launch numbering (e.g. straight vs VM): match by pos/layer/rank/symbol
            k = (p[0], p[3], p[2], p[4])
            j = seen.get(k, 0)
            seen[k] = j + 1
            lst = alt.get(k, [])
            q = lst[j] if j < len(lst) else None
        if q is None:
            continue
        if q[6] != p[6] or q[5] != p[5]:
            return {"pos": p[0], "launch": p[1], "rank": p[2], "layer": p[3], "symbol": p[4], "bytes": p[5],
                    "digest": p[6], "ref_digest": q[6], "ref_launch": q[1]}
    return {"match": True, "n": len(run)}


TRACE_RX = re.compile(r"pos (\d+) launch (\d+) (\S+) layer (-?\d+) (\S+) n (\d+) sum (\S+) abs (\S+) x0 (\S+)")


def diff_trace(fa, fb, tol):
    def load(f):
        return [m.groups() for m in TRACE_RX.finditer(read(f))]
    a, b = load(fa), load(fb)
    for x, y in zip(a, b):
        if x[:6] != y[:6]:
            return {"structure": f"trace layout differs at ref pos {x[0]} launch {x[1]} {x[2]}/{x[4]} vs {y[2]}/{y[4]}"}
        sa, sb = float(x[7]), float(y[7])
        if not math.isfinite(sb) or abs(sa - sb) > tol * max(1.0, abs(sa)):
            return {"pos": int(x[0]), "launch": int(x[1]), "symbol": x[2], "layer": int(x[3]), "buf": x[4],
                    "abs_ref": sa, "abs_cand": sb, "x0_ref": x[8], "x0_cand": y[8]}
    return {"match": True, "n": min(len(a), len(b))}


def token_divergence(ids_run, ids_ref):
    for i, (a, b) in enumerate(zip(ids_ref, ids_run)):
        if a != b:
            return i, a, b
    if len(ids_ref) != len(ids_run):
        return min(len(ids_ref), len(ids_run)), None, None
    return None


# ------------------------------------------------------------------------------------------------ skill rules
def keywords(sig):
    kw = {}

    def add(ws, w):
        for x in ws:
            kw[x.lower()] = max(kw.get(x.lower(), 0), w)

    st = sig["log"]
    codes = {s["code"] for s in st["status"]} | {s["status"] for s in st["stalled"]}
    if 1 in codes or any("descriptor" in s["what"] for s in st["status"]):
        add(["descriptor", "bad descriptor", "unknown descriptor", "opcode", "kernarg"], 3)
    if 2 in codes or any("AllReduce" in s["what"] for s in st["status"]):
        add(["AllReduce", "timeout", "epoch", "BAR0", "flag", "peer"], 3)
    if st["stalled"] or st["completion"]:
        add(["stall", "hang", "timeout", "AQL", "ring", "wait_idle", "packet"], 2)
    if st["fault"]:
        add(["page fault", "s_bfe_i64", "reset", "kernarg", "quarantine"], 3)
    if st["attach"]:
        add(["arena", "VRAM", "upload", "attach", "hot tier"], 2)
    mtp = sig.get("mtp")
    if mtp or st["mtp_ready"] or any(s["spec"].endswith("/0") is False and s["accept"] == 0 for s in st["sweep"]):
        add(["MTP", "nextn", "blk.42", "draft", "acceptance", "h_nextn", "eh_proj"], 2)
    if any(s["accept"] == 0 and s["spec"] != "0/0" for s in st["sweep"]):
        add(["0/47", "acceptance", "mean_accept", "argmax", "tropical"], 3)
    if mtp and mtp.get("experts"):
        add(["expert", "ExpertIndexed", "top-8", "router", "ids"], 2)
    dv = sig.get("dump")
    if dv and (dv.get("first") or dv.get("first_bad")):
        add(["parity", "bit-exact", "dump", "diverg", "readfirstlane", "RoPE"], 2)
        f = dv.get("first") or {}
        if f.get("nan_cand") or "NaN" in str(dv.get("why", "")):
            add(["NaN", "rsqrt", "eps", "FP16", "flush"], 3)
        row = f.get("ref_row") or dv.get("first_bad") or {}
        for t in re.split(r"[_.]", row.get("symbol", "") + "_" + row.get("buf", "")):
            if len(t) >= 3 and t not in ("vj", "bin"):
                add([t], 1)
    if sig.get("parity") and not sig["parity"].get("match"):
        add(["parity", "digest", "bit-exact", "rank"], 2)
    if sig.get("tokdiv"):
        add(["token-identical", "parity", "greedy", "divergence"], 2)
    for s in st["stalled"]:
        add([s["symbol"]], 3)
    mk = sig.get("mri_kernel") or {}
    if mk.get("top_bottleneck"):
        add({"SPILL": ["spill", "scratch", "VGPR"], "FLAT_OPS": ["flat_ops", "flat"], "ICACHE": ["I-cache", ".text"],
             "LOW_OCCUPANCY": ["occupancy", "VGPR", "waves"], "VMEM_STALL_LOW_OCC": ["occupancy", "VGPR"],
             "HBM_BOUND": ["bandwidth", "GB/s"], "GPU_IDLE": ["doorbell", "launch", "dispatch"]}
            .get(mk["top_bottleneck"], [mk["top_bottleneck"].lower()]), 2)
    if sig["log"]["rank_mri"]:
        add(["TP3", "rank", "BAR0", "tail"], 1)
    return kw


def match_rules(globpat, kw, top=6):
    if not kw:
        return []
    cands = []
    for f in sorted(glob.glob(globpat)):
        skill = os.path.basename(os.path.dirname(f))
        try:
            lines = read(f).splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            t = line.strip()
            if not re.match(r"^(-|\*|\d+\.|\|)\s*\S", t) or len(t) < 25:
                continue
            low = t.lower()
            score, hit = 0, []
            for k, w in kw.items():
                if (re.search(r"\b" + re.escape(k) + r"\b", low) if re.match(r"^\w+$", k) else k in low):
                    score += w
                    hit.append(k)
            if score >= 3 or (score >= 2 and len(hit) >= 2):
                cands.append((score, len(hit), skill, i, t, hit))
    cands.sort(key=lambda c: (-c[0], -c[1], c[2], c[3]))
    out, per = [], {}
    for c in cands:
        if per.get(c[2], 0) >= 2:  # at most 2 rules per skill: breadth over one noisy file
            continue
        per[c[2]] = per.get(c[2], 0) + 1
        out.append(c)
        if len(out) >= top:
            break
    return out


# -------------------------------------------------------------------------------------------------- rendering
def clip(s, n=230):
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= n else s[: n - 3] + "..."


def verdict(sig):
    st, dv, mtp = sig["log"], sig.get("dump"), sig.get("mtp")
    if st["fault"]:
        return f"GPU FAULT: {st['fault'][0]['text']}"
    if st["stalled"]:
        s = st["stalled"][0]
        return f"launch {s['launch']}/{s['of']} `{s['symbol']}` layer {s['layer']} rank {s['rank']} failed (status {s['status']}{', stalled' if s['why'] else ''})"
    if mtp and mtp.get("fail"):
        f = mtp["fail"]
        return f"MTP draft dispatch {f['disp']}/{f['n']} (gx={f['gx']} wg={f['wg']}) returned status {f['status']}" + \
               (f" -> {mtp['findings'][0]}" if mtp["findings"] else "")
    if st["status"]:
        s = st["status"][0]
        bad = [w for w in st["rank_wait"] if w["status"]]
        return f"kernel status {s['code']} ({s['what']})" + (f" on rank {','.join(str(w['rank']) for w in bad)}" if bad else "")
    if st["completion"]:
        c = st["completion"][0]
        return f"AQL completion failed on GPU {c['gpu']} ({c['state']})"
    if dv and dv.get("first"):
        f = dv["first"]
        return f"numerical divergence first at `{f['ref_row']['symbol']}` buf `{f['ref_row']['buf']}` (launch {f['ref_row']['launch']}), byte {f['byte_off']}"
    if dv and dv.get("first_bad"):
        return f"unhealthy buffer `{dv['first_bad']['buf']}` after `{dv['first_bad']['symbol']}`: {dv['why']}"
    if sig.get("parity") and not sig["parity"].get("match"):
        p = sig["parity"]
        return f"parity digest diverges at pos {p['pos']} launch {p['launch']} `{p['symbol']}` rank {p['rank']}"
    if sig.get("tokdiv"):
        i, a, b = sig["tokdiv"]
        return f"greedy tokens diverge at token {i} (ref {a} vs run {b})"
    if any(s["accept"] == 0 and s["spec"] != "0/0" for s in st["sweep"]):
        s = next(s for s in st["sweep"] if s["accept"] == 0 and s["spec"] != "0/0")
        return f"speculation accepts nothing: spec={s['spec']} mean_accept=0.00 (MTP/drafter parity)"
    if st["attach"]:
        return st["attach"][0]["text"]
    if st["errors"]:
        return f"first error line {st['errors'][0]['line']}: {st['errors'][0]['text']}"
    return "no failure signature recognised (check inputs)"


def render(sig, args):
    st = sig["log"]
    L = [f"# DIAGNOSIS - `{os.path.basename(args.run_log)}`",
         f"_vj_mri_diagnose.py, {time.strftime('%Y-%m-%d %H:%M')}; full JSON: `{os.path.join(args.out, 'diagnosis.json')}`_",
         "", f"**Verdict:** {clip(sig['verdict'], 300)}", "", "## 1. Failure signature"]
    sec = []
    for s in st["status"][:1]:
        sec.append(f"- log:{s['line']} kernel status {s['code']} ({s['what']})")
    for w in st["rank_wait"][:3]:
        sec.append(f"- r{w['rank']} status {w['status']} first-wait site {w['site']} tag {w['tag']} expected {w['expected']} observed {w['observed']}")
    for s in st["stalled"][:2]:
        sec.append(f"- log:{s['line']} launch {s['launch']}/{s['of']} `{s['symbol']}` layer {s['layer']} rank {s['rank']} status {s['status']} {clip(s['why'] or '', 80)}")
    for c in st["completion"][:2]:
        sec.append(f"- log:{c['line']} completion failed GPU {c['gpu']} ({c['state']})")
    for x in (st["fault"] + st["attach"])[:2]:
        sec.append(f"- log:{x['line']} {clip(x['text'], 160)}")
    if st["sweep"]:
        sw = st["sweep"]
        sec.append("- sweep: " + "; ".join(f"run{s['run']} {s['tok_s']:.1f} tok/s {s['ms_tok']:.2f} ms/tok spec={s['spec']} acc={s['accept']:.2f}" for s in sw[:3]))
    if st["sweep_same"]:
        sec.append(f"- {st['sweep_same'][0]}/{st['sweep_same'][1]} runs token-identical to run 0" + (f"; {clip(st['sweep_div'][0], 120)}" if st["sweep_div"] else ""))
    if not sec and st["errors"]:
        sec += [f"- log:{e['line']} {clip(e['text'], 160)}" for e in st["errors"][:3]]
    L += sec[:8] or ["- (no failure lines matched)"]

    L.append("## 2. First diverging op")
    sec = []
    dv = sig.get("dump")
    if dv and dv["mode"] == "pair":
        sec.append(f"- dumps: ref `{dv['ref']}` ({dv['n_ref']}) vs cand `{dv['cand']}` ({dv['n_cand']}); {len(dv['ok'])} buffer versions matched within tol (multi-version: {', '.join(dv['multi'][:4]) or 'none'})")
        if dv.get("carrier"):
            sec.append(f"- renamed carriers (same values, other buffer): {clip(', '.join(dv['carrier'][:4]), 160)}")
        f = dv.get("first")
        if f:
            ra, rb = f["ref_row"], f["cand_row"]
            sec.append(f"- **FIRST: buf `{ra['buf']}`** ref launch {ra['launch']} `{ra['symbol']}` vs cand launch {rb['launch']} `{rb['symbol']}` (layer {ra['layer']})")
            sec.append(f"- first differing byte offset **{f['byte_off']}**; first fp32 elem over tol **{f['elem']}** (byte {f['elem'] * 4 if f['elem'] >= 0 else -1}): ref {f['ref']!r} vs cand {f['cand']!r}")
            sec.append(f"- max|d|={f['max_abs']:.4g}, {f['n_bad']} elems over tol, cand NaN/Inf={f['nan_cand']}, sizes {f['size_ref']}/{f['size_cand']} B, "
                       f"versions ref/cand {f['versions']} (same-index cand version if counts match, else closest)" + (f"; also diverging: {', '.join(dv['also_diverging'][:4])}" if dv.get("also_diverging") else ""))
        else:
            sec.append("- all matched buffers identical within tolerance")
        if f and f.get("stale_of"):
            sec.append(f"- **cand `{f['cand_row']['buf']}` == ref {f['stale_of']}**, an EARLIER value: cand `{f['cand_row']['symbol']}` wrote no new data (skipped / wrong kernarg / wrong dst pointer)")
        if dv["unmatched"]:
            sec.append(f"- ref buffers with no cand counterpart: {clip(', '.join(dv['unmatched'][:8]), 150)}")
    elif dv and dv["mode"] == "single":
        b = dv.get("first_bad")
        sec.append(f"- single dump `{dv['dir']}` ({dv['n']} bufs, heuristic - path-specific carriers may be legitimately zero): " + (f"first unhealthy `{b['buf']}` after launch {b['launch']} `{b['symbol']}`: {dv['why']}" if b else "no NaN/Inf/all-zero buffer"))
    p = sig.get("parity")
    if p:
        sec.append("- parity digests: " + (f"all {p['n']} match ref" if p.get("match") else
                   f"**pos {p['pos']} launch {p['launch']} rank {p['rank']} layer {p['layer']} `{p['symbol']}`** {p['digest']} != ref {p['ref_digest']} (ref launch {p['ref_launch']})"))
    t = sig.get("trace")
    if t:
        sec.append("- VJ_VM_TRACE: " + (f"all {t['n']} launches match" if t.get("match") else t.get("structure") or
                   f"pos {t['pos']} launch {t['launch']} `{t['symbol']}` layer {t['layer']} buf {t['buf']}: abs {t['abs_ref']:.6g} vs {t['abs_cand']:.6g}, x0 {t['x0_ref']} vs {t['x0_cand']}"))
    if sig.get("tokdiv"):
        i, a, b = sig["tokdiv"]
        sec.append(f"- greedy token divergence at index {i}: ref {a} vs run {b}")
    L += sec[:7] or ["- no dump / parity / trace input (rerun with VJ_DUMP_LAYER=0 VJ_XRAY_JSON=1, or a --ref-log with [vj-parity])"]

    L.append("## 3. blk.42 MTP")
    sec = []
    if st["mtp_ready"]:
        sec.append(f"- {st['mtp_ready']['block']} ready: {st['mtp_ready']['info']}")
    m = sig.get("mtp")
    if m:
        f = m["fail"]
        sec.append(f"- {m['dispatches']} of {m['of']} draft dispatches logged; " + (f"**disp {f['disp']} FAILED status {f['status']}** (gx={f['gx']} wg={f['wg']} kb={f['kb']})" if f else "all status 0"))
        if m["ops"]:
            sec.append(f"- program ({m['ops']} ops): {clip(m['hist'], 260)}")
        sec += [f"- {clip(x, 200)}" for x in m["experts"][:3]]
        sec += [f"- FINDING: {clip(x, 200)}" for x in m["findings"][:3]]
        if m.get("notes"):
            sec.append(f"- {len(m['notes'])} ExpertIndexed ops (op{m['notes'][:6]}) logged without `ed:` expert ids: binary predates the ids dump - rebuild for ids")
        if f and not m["findings"]:
            sec.append(f"- no descriptor anomaly visible host-side: status {f['status']} comes from inside disp {f['disp']}'s kernel (opcode coverage / kernarg ABI)")
    elif not st["mtp_ready"]:
        sec.append("- no MTP lines (rerun with VJ_MTP_DBG=1 for per-dispatch status + expert ids)")
    L += sec[:9]

    L.append("## 4. Time: sync_breakdown top-5 + per-rank")
    sec = []
    if st["sync"]:
        sb = st["sync"][-1]
        tot = sum(x[2] for x in sb["items"]) or 1.0
        top = sorted(sb["items"], key=lambda x: -x[2])[:5]
        sec.append(f"- pos={sb['pos']} total {tot:.2f} ms (serialized, per-launch wait included): " +
                   ", ".join(f"`{k}` {ms:.2f} ms x{n} ({100 * ms / tot:.0f}%)" for k, n, ms in top))
    if st["rank_mri_sum"]:
        sec += [f"- {clip(x, 220)}" for x in st["rank_mri_sum"][:2]]
    elif st["rank_mri"]:
        worst = max(st["rank_mri"], key=lambda x: x["wall"])
        sec.append(f"- slowest VJ_RANK_MRI {worst['tag']} pos={worst['pos']}: wall {worst['wall']:.3f} gpu {worst['gpu']:.3f} host {worst['host']:.3f} ms {clip(worst['rest'], 140)}")
    if st["step_profile"]:
        sp = st["step_profile"][-1]
        sec.append(f"- step_profile pos={int(sp[0])}: prep {sp[1]:.2f} gpu {sp[2]:.2f} down {sp[3]:.2f} total {sp[4]:.2f} ms")
    if st["op_profile"]:
        sec.append(f"- op_profile pos={st['op_profile'][-1][0]}: {clip(st['op_profile'][-1][1], 200)}")
    mk = sig.get("mri_kernel")
    if mk:
        sec.append(f"- kernel MRI: top bottleneck **{mk.get('top_bottleneck')}**, {mk.get('kernel_us')} us, {mk.get('bw_pct_peak')}% HBM peak ({mk.get('backend')})")
    L += sec[:5] or ["- no timing lines (rerun with VJ_SYNC_STEP=<pos> or VJ_RANK_MRI=1)"]

    L.append("## 5. Matching skill rules")
    rules = sig.get("rules") or []
    L += [f"- `{s}`:{i} [{', '.join(h[:4])}] {clip(t, 210)}" for _, _, s, i, t, h in rules] or ["- no rule scored above threshold"]

    L.append("## 6. Next steps for the worker")
    L += next_steps(sig)
    L.append("## Inputs")
    L.append(f"- run `{args.run_log}`" + (f"; ref `{args.ref_log}`" if args.ref_log else "") +
             (f"; mtp `{args.mtp_log}`" if args.mtp_log else "") + (f"; dumps {', '.join('`' + d + '`' for d in sig.get('dump_dirs', []))}" if sig.get("dump_dirs") else ""))
    if sig.get("dump_skipped"):
        L.append(f"- ignored stale auto dumps (>{args.dump_window:g} h from log mtime; pass --dump to force): {', '.join(sig['dump_skipped'][:3])}")
    if len(L) > MAX_LINES:
        L = L[: MAX_LINES - 1] + [f"_(truncated to {MAX_LINES} lines; see diagnosis.json)_"]
    return "\n".join(L) + "\n"


def next_steps(sig):
    st, out = sig["log"], []
    dv, m = sig.get("dump"), sig.get("mtp")
    if dv and dv.get("first"):
        r, c = dv["first"]["ref_row"], dv["first"]["cand_row"]
        out.append(f"- Suspect cand launch {c['launch']} `{c['symbol']}` (ref: launch {r['launch']} `{r['symbol']}`, layer {r['layer']}): replay it alone on the CPU-emu parity harness and diff `{r['buf']}` from byte {dv['first']['byte_off']}"
                   + ("; first check its kernarg / dst VA (output is stale)." if dv["first"].get("stale_of") else "."))
    if m and m.get("fail"):
        out.append(f"- MTP disp {m['fail']['disp']}: bisect its {m['ops']} ops (VJ_MTP_DBG=1) - check each opcode is handled by that batched kernel and kernarg size kb={m['fail']['kb']} matches its ABI.")
    if any(w["status"] & 2 for w in st["rank_wait"]) or any(s["code"] & 2 for s in st["status"]):
        out.append("- AllReduce timeout: compare per-rank first-wait site/tag/expected epoch; a lagging rank's epoch mismatch = host epoch/kernarg bug, matching = peer stall (run with VJ_RANK_MRI=1).")
    if st["stalled"]:
        s = st["stalled"][0]
        out.append(f"- Gate `{s['symbol']}` offline (vj_strict_gate.py) and microbench it (vj_mri_kernel.py) before any full reload.")
    if any(s["accept"] == 0 and s["spec"] != "0/0" for s in st["sweep"]):
        out.append("- 0 acceptance: check full-vocab tropical argmax, post-output_norm h_nextn feed and RoPE layout (vegajet-mtp-and-spec).")
    if not out:
        out.append("- Collect missing evidence: VJ_DUMP_LAYER=0 + reference dump, VJ_MTP_DBG=1, VJ_SYNC_STEP=<pos>, VJ_RANK_MRI=1.")
    return out[:4]


# --------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_log")
    ap.add_argument("--ref-log")
    ap.add_argument("--dump", action="append", default=None, help="VJ_DUMP_LAYER dir (repeatable; default /tmp/vj_dump_layer0_*)")
    ap.add_argument("--no-auto-dump", action="store_true", help="do not pick up /tmp/vj_dump_layer0_* automatically")
    ap.add_argument("--dump-window", type=float, default=2.0, help="auto dumps must be within N hours of the run log mtime")
    ap.add_argument("--mtp-log")
    ap.add_argument("--trace")
    ap.add_argument("--ref-trace")
    ap.add_argument("--mri-kernel", help="mri_kernel.json from vj_mri_kernel.py")
    ap.add_argument("--skills", default=SKILLS)
    ap.add_argument("--desc-hpp", default=DESC_HPP, help="vj_vm_desc.hpp (opcode names)")
    ap.add_argument("--tol", type=float, default=1e-4, help="relative fp32 tolerance (|d| > tol*max(1,|ref|))")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or f"/tmp/vj-mri-diag-{time.strftime('%Y%m%d-%H%M%S')}"
    os.makedirs(a.out, exist_ok=True)

    text = read(a.run_log)
    sig = {"log": parse_log(text)}
    opnames = load_opcodes(a.desc_hpp)
    mtp_text = read(a.mtp_log) if a.mtp_log else (text if "[mtp_dbg]" in text else "")
    if mtp_text:
        a.mtp_log = a.mtp_log or a.run_log
        sig["mtp"] = parse_mtp(mtp_text, opnames)
    dirs = a.dump or []
    if not dirs and not a.no_auto_dump:  # auto: only dumps written within --dump-window of the run log
        lt = os.path.getmtime(a.run_log)
        for d in sorted(glob.glob("/tmp/vj_dump_layer0_*")):
            if abs(os.path.getmtime(d) - lt) <= a.dump_window * 3600:
                dirs.append(d)
            else:
                sig.setdefault("dump_skipped", []).append(d)
    if dirs:
        sig["dump_dirs"] = dirs
        sig["dump"] = diff_dumps(dirs, a.tol)
    if a.ref_log:
        ref = parse_log(read(a.ref_log))
        sig["parity"] = diff_parity(sig["log"]["parity"], ref["parity"])
        if ref["sweep_ids"] and sig["log"]["sweep_ids"]:
            r0 = ref["sweep_ids"][min(ref["sweep_ids"])]
            for k in sorted(sig["log"]["sweep_ids"]):
                d = token_divergence(sig["log"]["sweep_ids"][k], r0)
                if d:
                    sig["tokdiv"] = d
                    break
    elif len(sig["log"]["sweep_ids"]) > 1:  # runs inside one log vs run 0
        ids = sig["log"]["sweep_ids"]
        for k in sorted(ids)[1:]:
            d = token_divergence(ids[k], ids[min(ids)])
            if d:
                sig["tokdiv"] = d
                break
    if a.trace and a.ref_trace:
        sig["trace"] = diff_trace(a.ref_trace, a.trace, a.tol)
    if a.mri_kernel and os.path.exists(a.mri_kernel):
        sig["mri_kernel"] = json.load(open(a.mri_kernel))
    sig["keywords"] = keywords(sig)
    sig["rules"] = match_rules(a.skills, sig["keywords"])
    sig["verdict"] = verdict(sig)
    zero = next((x for x in sig["log"]["sweep"] if x["accept"] == 0 and x["spec"] != "0/0"), None)
    if zero and "accepts nothing" not in sig["verdict"]:
        sig["verdict"] += f" | also: speculation accepts nothing (spec={zero['spec']})"

    md = render(sig, a)
    with open(os.path.join(a.out, "DIAGNOSIS.md"), "w") as fh:
        fh.write(md)

    def default(o):
        return str(o)
    slim = {k: v for k, v in sig.items() if k != "log"}
    slim["log"] = {k: (v[:40] if isinstance(v, list) else v) for k, v in sig["log"].items()}
    with open(os.path.join(a.out, "diagnosis.json"), "w") as fh:
        json.dump(slim, fh, indent=1, default=default)
    sys.stdout.write(md)
    print(f"[vj-mri-diagnose] wrote {os.path.join(a.out, 'DIAGNOSIS.md')} ({md.count(chr(10))} lines)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
