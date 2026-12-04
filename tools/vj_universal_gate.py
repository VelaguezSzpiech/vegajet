#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline gate for the universal engine: code-object ISA, decode telemetry, UMC CE and parity.

Standard library only. Reads files; never opens a device node, never runs a code object, never
talks to a GPU. Everything it checks is something the repo already prints, so a missing input is
SKIP with the reason stated, never a fabricated pass.

Phases
  isa        per code object: unbundle a clang offload bundle, then metadata and instruction checks
  telemetry  dispatches/token and achieved GB/s against two labelled HBM2 ceilings
  umc        UMC correctable-error delta per soak window
  parity     float 129/129 reference path, DP4A / MTP path against the float reference

Line formats parsed (as printed today; see cli/soak.cpp, core/bench_json.cpp, tools/scorecard.py)
  [BENCH tg128 raw M=1] 174.25 tok/s (5.74 ms/tok) | eff_HBM2=1093.9 GB/s (45.1% of 2426.4 GB/s calibrated) | real_read=6.283 GB/tok | disp/tok=100
  [BENCH tg128 raw M=1] 174.25 tok/s (5.74 ms/tok) | disp/tok=100 | vs_base=129/129 (first_diff=-1)
  [BENCH tg128 MTP K=4] 60.00 tok/s (4.00x vs raw) | lossless=128/128 (first_diff=-1) | acc=3/4 (75.0%)
  [KSTAMP] gpu=0 tok=17 name=moe_gu start=123456789 end=123459000
  [KWALL]  gpu=0 tok=17 start=123450000 end=123790000
  [SOAK gpu0 <id>] B: full arena  passes=3  820.0 GB/s by s_memrealtime (0.624 ms/pass)  795.0 GB/s by host wall (0.644 ms/pass)  mismatches=0
  [SOAK gpu0 <id>] umc CE delta=0 | chunk 1 (arena +4.0 GiB): CE=0 mismatches=0
  mtp_vs_plain=128/128
  kld=0.0040
A soak line carries a PCI address after the GPU index; it is parsed for the index only and never
echoed, so this tool's own output stays free of hardware identifiers.

Ceilings
  calibrated  sum of the per-GPU calibrated streaming ceilings in the hardware profile (2426.4 GB/s
              on the three-card reference rig); --hw-profile, else VEGAJET_HW_PROFILE, else the
              default path. A profile that is absent or carries no positive ceiling is reported as
              SKIP and the documented constant is labelled a fallback, never a measurement.
  raw-soak    2973 GB/s, the aggregate the uncalibrated soak run reaches. A different measurement,
              so it is always reported as its own row and never merged with the calibrated one.

Exit codes
  0  every requested phase passed
  1  a gate failed
  2  nothing failed but at least one phase was skipped for a missing input
"""

import argparse
import json
import os
import re
import subprocess
import sys

EXIT_PASS, EXIT_FAIL, EXIT_SKIP = 0, 1, 2

LLVM_OBJDUMP = os.environ.get("VJ_LLVM_OBJDUMP", "llvm-objdump-18")
LLVM_READOBJ = os.environ.get("VJ_LLVM_READOBJ", "llvm-readobj-18")
LLVM_READELF = os.environ.get("VJ_LLVM_READELF", "llvm-readelf-18")
BUNDLER = os.environ.get("VJ_CLANG_BUNDLER", "clang-offload-bundler-18")
BUNDLE_TARGET = "hipv4-amdgcn-amd-amdhsa--gfx906"
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"

# Documented fallback: the three-card reference rig's calibrated aggregate. Used only when no
# readable profile is available, and labelled as a fallback so it cannot be mistaken for a
# measurement taken on the machine running this gate.
CALIBRATED_AGGREGATE_FALLBACK_GBS = 2426.4
RAW_SOAK_AGGREGATE_GBS = 2973.0

TEXT_LIMIT_B = 24576
VGPR_LIMIT_STREAM = 48
VGPR_LIMIT_SUPER = 64

# Kernel class: a stream GEMV is a single matrix-vector pass; a super-kernel fuses a whole block.
STREAM_HINTS = re.compile(r"(gemv|dot4|dot8|dp4a|dequant|q4a8|q8)", re.I)

RE_NOTE_FIELD = re.compile(r"^\s+\.([a-z_0-9]+):\s*(\S+)\s*$")
# LLVM renders one bullet per kernel at two spaces and each argument at six, so the exact indent is
# what separates a kernel record from its argument list.
RE_KERNEL_START = re.compile(r"^  -\s+\.")
RE_SYMFUNC = re.compile(r"^\s*\d+:\s+([0-9a-fA-F]+)\s+(\d+)\s+FUNC\s+\S+\s+\S+\s+\d+\s+(\S+)\s*$")
RE_BENCH = re.compile(r"\[BENCH tg(\d+)\s+([^\]]*)\]\s+([0-9.]+) tok/s(?:\s+\(([0-9.]+) ms/tok\))?")
RE_DISP = re.compile(r"disp/tok=(\d+)")
RE_EFF = re.compile(r"eff_HBM2=([0-9.]+) GB/s \(([0-9.]+)% of ([0-9.]+) GB/s calibrated\)")
RE_READ = re.compile(r"real_read=([0-9.]+) GB/tok")
RE_VS_BASE = re.compile(r"vs_base=(\d+)/(\d+) \(first_diff=(-?\d+)\)")
RE_LOSSLESS = re.compile(r"lossless=(\d+)/(\d+)(?: \(first_diff=(-?\d+)\))?")
RE_ACC = re.compile(r"acc=(\d+)/(\d+)")
RE_KSTAMP = re.compile(r"\[KSTAMP\]\s+gpu=(\d+)\s+tok=(\d+)\s+name=(\S+)\s+start=(\d+)\s+end=(\d+)")
RE_KWALL = re.compile(r"\[KWALL\]\s+gpu=(\d+)\s+tok=(\d+)\s+start=(\d+)\s+end=(\d+)")
RE_SOAK_CE = re.compile(r"\[SOAK gpu(\d+)[^\]]*\]\s+umc CE delta=(\d+)")
RE_SOAK_CHUNK = re.compile(r"chunk (\d+) \(arena \+([0-9.]+) GiB\): CE=(\d+) mismatches=(\d+)")
RE_MTP_PLAIN = re.compile(r"mtp_vs_plain=(\d+)/(\d+)")
RE_KLD = re.compile(r"\bkld=([0-9.]+)")


class Report:
    """Collected rows. A phase adds PASS/FAIL/SKIP rows; the exit code follows the worst one."""

    def __init__(self):
        self.rows = []

    def add(self, phase, name, status, detail, **extra):
        row = {"phase": phase, "name": name, "status": status, "detail": detail}
        row.update(extra)
        self.rows.append(row)
        return row

    def counts(self):
        c = {"PASS": 0, "FAIL": 0, "SKIP": 0}
        for r in self.rows:
            c[r["status"]] = c.get(r["status"], 0) + 1
        return c

    def exit_code(self):
        c = self.counts()
        if c.get("FAIL"):
            return EXIT_FAIL
        if c.get("SKIP"):
            return EXIT_SKIP
        return EXIT_PASS

    def print_text(self):
        for r in self.rows:
            print("  %-4s %-28s %s" % (r["status"], r["name"], r["detail"]))
        c = self.counts()
        print("gate: %d pass, %d fail, %d skip" % (c.get("PASS", 0), c.get("FAIL", 0), c.get("SKIP", 0)))

    def print_json(self):
        print(json.dumps({"rows": self.rows, "counts": self.counts(), "exit": self.exit_code()}, indent=2))


def run(cmd):
    """Runs one of the LLVM helpers. Returns (rc, stdout+stderr)."""
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    except FileNotFoundError:
        return 127, "missing tool: %s" % cmd[0]
    return p.returncode, p.stdout.decode("utf-8", "replace")


# --------------------------------------------------------------------------- code objects


def unbundle(path, workdir):
    """Writes a raw ELF copy when the file is a clang offload bundle; returns (path, error)."""
    with open(path, "rb") as f:
        head = f.read(len(BUNDLE_MAGIC))
    if head != BUNDLE_MAGIC:
        return path, None
    out = os.path.join(workdir, os.path.basename(path) + ".unbundled")
    rc, text = run([BUNDLER, "--type=o", "--targets=" + BUNDLE_TARGET, "--input=" + path,
                    "--output=" + out, "--unbundle"])
    if rc != 0:
        tail = text.strip().splitlines()[-1] if text.strip() else ""
        return None, "unbundle failed (rc=%d): %s" % (rc, tail)
    return out, None


def parse_metadata(text):
    """AMDHSA kernel records from the readobj note dump. Fields that are absent stay absent."""
    kernels = []
    cur = None
    for line in text.splitlines():
        if RE_KERNEL_START.match(line):
            if cur:
                kernels.append(cur)
            cur = {}
            continue
        if cur is None:
            continue
        if re.match(r"^amdhsa\.|^\.\.\.", line):
            kernels.append(cur)
            cur = None
            continue
        m = RE_NOTE_FIELD.match(line)
        if m:
            cur[m.group(1)] = m.group(2).strip('"')
    if cur:
        kernels.append(cur)
    return kernels


def parse_text_sizes(text):
    """FUNC symbol sizes from the ELF symbol table, by name."""
    sizes = {}
    for line in text.splitlines():
        m = RE_SYMFUNC.match(line)
        if m:
            sizes[m.group(3)] = int(m.group(2))
    return sizes


def count_lds_dword(disasm):
    """MUBUF LDS-direct loads: buffer loads carrying the lds modifier (banned on gfx906)."""
    n = 0
    for line in disasm.splitlines():
        if "buffer_load" not in line:
            continue
        body = line.split("//")[0]
        if re.search(r"\blds\b", body):
            n += 1
    return n


def kernel_class(name, default_class):
    if default_class != "auto":
        return default_class
    return "stream" if STREAM_HINTS.search(name) else "super"


def gate_code_object(report, path, workdir, default_class, isa_scan_bin):
    name = os.path.basename(path)
    raw, err = unbundle(path, workdir)
    if err:
        report.add("isa", name, "FAIL", err)
        return
    rc, notes = run([LLVM_READOBJ, "--notes", raw])
    if rc != 0:
        report.add("isa", name, "FAIL", "llvm-readobj failed (rc=%d); not a gfx906 code object" % rc)
        return
    kernels = parse_metadata(notes)
    if not kernels:
        report.add("isa", name, "FAIL", "no amdhsa.kernels metadata")
        return
    rc, syms = run([LLVM_READELF, "-s", raw])
    sizes = parse_text_sizes(syms) if rc == 0 else {}
    rc, disasm = run([LLVM_OBJDUMP, "-d", "--no-show-raw-insn", raw])
    lds = count_lds_dword(disasm) if rc == 0 else None

    required = ("name", "vgpr_count", "sgpr_count", "vgpr_spill_count", "private_segment_fixed_size",
                "group_segment_fixed_size", "wavefront_size", "uses_dynamic_stack")
    for k in kernels:
        missing = [f for f in required if f not in k]
        if missing:
            report.add("isa", name, "FAIL",
                       "kernel %s: metadata lacks %s" % (k.get("name", "?"), ", ".join(missing)))
            return
        kname = k["name"]
        try:
            vgpr = int(k["vgpr_count"], 0)
            sgpr = int(k["sgpr_count"], 0)
            vspill = int(k["vgpr_spill_count"], 0)
            sspill = int(k.get("sgpr_spill_count", "0"), 0)
            priv = int(k["private_segment_fixed_size"], 0)
            lds_user = int(k["group_segment_fixed_size"], 0)
            wave = int(k["wavefront_size"], 0)
        except ValueError:
            report.add("isa", kname, "FAIL", "non-numeric metadata field")
            return
        symbol = k.get("symbol", kname).strip()
        code = sizes.get(symbol, sizes.get(kname, 0))
        klass = kernel_class(kname, default_class)
        limit = VGPR_LIMIT_STREAM if klass == "stream" else VGPR_LIMIT_SUPER

        if priv != 0:
            report.add("isa", kname, "FAIL", "%d B private segment: spills to scratch" % priv)
            continue
        if vspill != 0:
            report.add("isa", kname, "FAIL", "vgpr_spill_count=%d" % vspill)
            continue
        if vgpr > limit:
            report.add("isa", kname, "FAIL", "vgpr_count=%d over the %s limit %d" % (vgpr, klass, limit))
            continue
        if wave != 64:
            report.add("isa", kname, "FAIL", "wavefront_size=%d, not Wave64" % wave)
            continue
        if k["uses_dynamic_stack"] != "false":
            report.add("isa", kname, "FAIL", "uses_dynamic_stack=%s" % k["uses_dynamic_stack"])
            continue
        if code == 0:
            report.add("isa", kname, "FAIL", "no text symbol size for %s" % symbol)
            continue
        if code >= TEXT_LIMIT_B:
            report.add("isa", kname, "FAIL", "text=%d B at or over %d B" % (code, TEXT_LIMIT_B))
            continue
        if lds is None:
            report.add("isa", kname, "SKIP", "no disassembly: LDS-direct loads not counted")
            continue
        if lds != 0:
            report.add("isa", kname, "FAIL", "lds_dword=%d (LDS-direct loads are banned on gfx906)" % lds)
            continue
        note = "vgpr=%d/%d %s text=%d B lds_dword=0 priv=0 B" % (vgpr, limit, klass, code)
        if sspill:
            note += " sgpr=%d sgpr_spill=%d (lanes, no scratch)" % (sgpr, sspill)
        if lds_user:
            note += " lds_used=%d B" % lds_user
        report.add("isa", kname, "PASS", note)

    if isa_scan_bin and os.path.isfile(isa_scan_bin):
        rc, text = run([isa_scan_bin, raw])
        line = text.strip().splitlines()[0] if text.strip() else ""
        # The scanner echoes the path it was given; keep the counters, drop the path.
        if ":" in line:
            line = line.split(":", 1)[1].strip()
        status = "PASS" if rc == 0 and " lds_dword=0" in line else "FAIL"
        report.add("isa", name + " [cross-check]", status, line[:200] or "no output")


# --------------------------------------------------------------------------- profile ceiling


def default_profile_path():
    override = os.environ.get("VEGAJET_HW_PROFILE")
    if override:
        return override
    return os.path.join(os.path.expanduser("~"), ".config", "vegajet", "hw_profile.json")


def load_calibrated_ceiling(report, path):
    """Aggregate calibrated streaming ceiling. Returns (gbs, label); gbs is None when absent."""
    probe = path or default_profile_path()
    try:
        with open(probe, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        report.add("telemetry", "ceiling", "SKIP",
                   "no readable hardware profile at %s; calibrated percentage not computed" % probe)
        return None, "absent"
    total = 0.0
    used = 0
    for g in doc.get("gpus") or []:
        try:
            bw = float(g.get("bw_hbm_gbs", 0.0))
        except (TypeError, ValueError):
            bw = 0.0
        if bw > 0.0:
            total += bw
            used += 1
    if used == 0:
        report.add("telemetry", "ceiling", "SKIP", "profile carries no positive per-card ceiling")
        return None, "absent"
    return total, "profile(%d card%s)" % (used, "" if used == 1 else "s")


# --------------------------------------------------------------------------- telemetry


def read_text(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def gate_telemetry(report, log_path, calibrated, calibrated_label, expected_ceiling):
    log = read_text(log_path)
    if log is None:
        report.add("telemetry", "log", "SKIP", "cannot read %s" % log_path)
        return
    raw = None
    for line in log.splitlines():
        m = RE_BENCH.search(line)
        if m and "raw" in m.group(2):
            raw = (line, m)
            break
    if raw is None:
        report.add("telemetry", "dispatch", "SKIP",
                   "no raw decode line in %s" % os.path.basename(log_path))
        return
    line, _ = raw
    disp = RE_DISP.search(line)
    if disp:
        d = int(disp.group(1))
        report.add("telemetry", "dispatches/token", "PASS" if d > 0 else "FAIL",
                   "%d dispatches per token" % d)
    else:
        report.add("telemetry", "dispatches/token", "SKIP", "raw line carries no disp/tok= field")

    # Device stamps: dispatches per (gpu, token) window, from the documented KSTAMP/KWALL format.
    stamps = {}
    walls = {}
    for l in log.splitlines():
        m = RE_KSTAMP.search(l)
        if m:
            key = (int(m.group(1)), int(m.group(2)))
            stamps[key] = stamps.get(key, 0) + 1
            continue
        w = RE_KWALL.search(l)
        if w:
            walls[(int(w.group(1)), int(w.group(2)))] = int(w.group(4)) - int(w.group(3))
    if stamps:
        per_token = sorted(stamps.values())
        mean = sum(per_token) / float(len(per_token))
        status = "PASS" if walls else "SKIP"
        detail = "device stamps: %d token window(s), mean %.2f dispatches/token" % (len(per_token), mean)
        if not walls:
            detail += "; no wall line, host share not accounted"
        report.add("telemetry", "device dispatches/token", status, detail)

    eff = RE_EFF.search(line)
    if not eff:
        report.add("telemetry", "achieved bandwidth", "SKIP", "raw line carries no eff_HBM2= field")
        return
    gbs = float(eff.group(1))
    fields = {"gbs": gbs}
    read = RE_READ.search(line)
    if read:
        fields["read_gb_per_tok"] = float(read.group(1))
    if calibrated:
        pct = 100.0 * gbs / calibrated
        report.add("telemetry", "vs calibrated aggregate", "PASS",
                   "%.1f of %.1f GB/s = %.1f %% [%s]" % (gbs, calibrated, pct, calibrated_label), **fields)
    pct_raw = 100.0 * gbs / RAW_SOAK_AGGREGATE_GBS
    report.add("telemetry", "vs raw soak", "PASS",
               "%.1f of %.1f GB/s = %.1f %% [raw-soak]" % (gbs, RAW_SOAK_AGGREGATE_GBS, pct_raw))
    if expected_ceiling:
        stated = float(eff.group(3))
        if abs(stated - expected_ceiling) > max(1.0, 0.005 * expected_ceiling):
            report.add("telemetry", "ceiling agreement", "FAIL",
                       "line states %.1f GB/s calibrated, profile sums to %.1f GB/s" % (stated, expected_ceiling))


# --------------------------------------------------------------------------- UMC CE


def gate_umc(report, log_path):
    log = read_text(log_path)
    if log is None:
        report.add("umc", "log", "SKIP", "cannot read %s" % log_path)
        return
    windows = []
    for line in log.splitlines():
        m = RE_SOAK_CE.search(line)
        if not m:
            continue
        chunks = [(int(c.group(1)), float(c.group(2)), int(c.group(3)), int(c.group(4)))
                  for c in RE_SOAK_CHUNK.finditer(line)]
        windows.append((int(m.group(1)), int(m.group(2)), chunks))
    if not windows:
        report.add("umc", "ce delta", "SKIP",
                   "no CE delta line in %s (the soak emitter is the only source)" % os.path.basename(log_path))
        return
    for idx, ce, chunks in windows:
        detail = "gpu%d window: CE delta=%d over %d chunk window(s)" % (idx, ce, len(chunks) or 1)
        dirty = [c for c in chunks if c[2] or c[3]]
        if dirty:
            detail += "; " + ", ".join("chunk %d (arena +%.1f GiB) CE=%d mismatches=%d" % c for c in dirty)
        report.add("umc", "gpu%d" % idx, "FAIL" if (ce or dirty) else "PASS", detail)


# --------------------------------------------------------------------------- parity


def gate_parity(report, log_path, kld_max):
    log = read_text(log_path)
    if log is None:
        report.add("parity", "log", "SKIP", "cannot read %s" % log_path)
        return
    vs = None
    mp = None
    kld = None
    for line in log.splitlines():
        if vs is None:
            vs = RE_VS_BASE.search(line)
        if mp is None:
            mp = RE_MTP_PLAIN.search(line)
        if kld is None:
            m = RE_KLD.search(line)
            if m:
                kld = float(m.group(1))
    if vs is None:
        report.add("parity", "float 129/129", "SKIP",
                   "no vs_base line in %s" % os.path.basename(log_path))
    else:
        a, b, d = int(vs.group(1)), int(vs.group(2)), int(vs.group(3))
        ok = a == 129 and b == 129 and d == -1
        report.add("parity", "float 129/129", "PASS" if ok else "FAIL",
                   "vs_base=%d/%d first_diff=%d%s"
                   % (a, b, d, "" if ok else " (gate needs 129/129, first_diff=-1)"))
    if mp is None:
        report.add("parity", "DP4A MTP-vs-plain", "SKIP",
                   "no mtp_vs_plain line: the DP4A path was not run into this log")
    else:
        a, b = int(mp.group(1)), int(mp.group(2))
        ok = b > 0 and a == b
        report.add("parity", "DP4A MTP-vs-plain", "PASS" if ok else "FAIL",
                   "mtp_vs_plain=%d/%d%s" % (a, b, "" if ok else " (needs 100 %)"))
    if kld is None:
        report.add("parity", "KLD vs float", "SKIP", "no kld line: no float reference in this log")
    else:
        report.add("parity", "KLD vs float", "PASS" if kld <= kld_max else "FAIL",
                   "kld=%.4f <= %.4f (near-tie window)" % (kld, kld_max))


# --------------------------------------------------------------------------- self-test


SELFTEST_NOTES = """amdhsa.kernels:
  - .args:
      - .address_space:  global
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
    .group_segment_fixed_size: 16
    .kernarg_segment_size: 280
    .name:           vj_vm_block
    .private_segment_fixed_size: 0
    .sgpr_count:     100
    .sgpr_spill_count: 0
    .symbol:         vj_vm_block.kd
    .uses_dynamic_stack: false
    .vgpr_count:     64
    .vgpr_spill_count: 0
    .wavefront_size: 64
  - .group_segment_fixed_size: 0
    .kernarg_segment_size: 64
    .name:           vj_gemv_q8_dp4a
    .private_segment_fixed_size: 0
    .sgpr_count:     30
    .sgpr_spill_count: 0
    .symbol:         vj_gemv_q8_dp4a.kd
    .uses_dynamic_stack: false
    .vgpr_count:     40
    .vgpr_spill_count: 0
    .wavefront_size: 64
...
"""

SELFTEST_SYMS = """Symbol table '.dynsym' contains 3 entries:
   Num:    Value          Size Type    Bind   Vis       Ndx Name
     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT   UND
     1: 0000000000002400  8464 FUNC    GLOBAL PROTECTED   7 vj_vm_block
     2: 0000000000004600  6028 FUNC    GLOBAL PROTECTED   7 vj_gemv_q8_dp4a
"""

SELFTEST_DISASM = """0000000000002400 <vj_vm_block>:
	s_load_dword s33, s[4:5], 0x8
	buffer_load_dword v1, v[2:3], s[4:5], 0 offen
	ds_read_b128 v[4:7], v0
"""

SELFTEST_LOG = """[BENCH tg128 raw M=1] 174.25 tok/s (5.74 ms/tok) | eff_HBM2=1093.9 GB/s (45.1% of 2426.4 GB/s calibrated) | real_read=6.283 GB/tok | disp/tok=100
[BENCH tg128 raw M=1] 174.25 tok/s (5.74 ms/tok) | disp/tok=100 | vs_base=129/129 (first_diff=-1)
[BENCH tg128 MTP K=4] 60.00 tok/s (4.00x vs raw) | lossless=128/128 (first_diff=-1) | acc=3/4 (75.0%)
mtp_vs_plain=128/128
kld=0.0040
[KSTAMP] gpu=0 tok=17 name=moe_gu start=123456789 end=123459000
[KSTAMP] gpu=0 tok=17 name=moe_down start=123459100 end=123460000
[KWALL]  gpu=0 tok=17 start=123450000 end=123790000
[SOAK gpu0 card0] B: full arena  passes=3  820.0 GB/s by s_memrealtime (0.624 ms/pass)  795.0 GB/s by host wall (0.644 ms/pass)  mismatches=0
[SOAK gpu0 card0] umc CE delta=0 | chunk 1 (arena +4.0 GiB): CE=0 mismatches=0
"""


def selftest():
    """Exercises every parser on synthetic fixtures. No GPU, no code object, no toolchain."""
    failures = []

    def expect(cond, what):
        if not cond:
            failures.append(what)
        print("  %-4s %s" % ("ok" if cond else "FAIL", what))

    kernels = parse_metadata(SELFTEST_NOTES)
    expect(len(kernels) == 2, "metadata parser finds two kernels")
    expect(kernels[0]["name"] == "vj_vm_block", "metadata keeps field values")
    expect(kernels[0]["vgpr_count"] == "64", "metadata exposes vgpr_count")
    expect(kernel_class("vj_vm_block", "auto") == "super", "vm block classifies as super-kernel")
    expect(kernel_class("vj_gemv_q8_dp4a", "auto") == "stream", "gemv classifies as stream")

    sizes = parse_text_sizes(SELFTEST_SYMS)
    expect(sizes.get("vj_vm_block") == 8464, "symbol sizes parsed")
    expect(sizes.get("vj_gemv_q8_dp4a") == 6028, "second symbol size parsed")
    expect(count_lds_dword(SELFTEST_DISASM) == 0, "plain buffer load is not an lds_dword")
    expect(count_lds_dword("\tbuffer_load_dword v1, v[2:3], s[4:5], 0 offen lds\n") == 1,
           "LDS-direct buffer load is counted")

    lines = SELFTEST_LOG.splitlines()
    raws = [RE_BENCH.search(l) for l in lines if RE_BENCH.search(l) and "raw" in RE_BENCH.search(l).group(2)]
    expect(len(raws) == 2, "raw bench lines found")
    expect(RE_DISP.search(lines[0]).group(1) == "100", "disp/tok parsed")
    eff = RE_EFF.search(lines[0])
    expect(abs(float(eff.group(1)) - 1093.9) < 1e-6, "eff_HBM2 parsed")
    expect(abs(float(eff.group(3)) - 2426.4) < 1e-6, "stated calibrated ceiling parsed")
    expect(RE_VS_BASE.search(lines[1]).group(3) == "-1", "first_diff parses a negative value")
    expect(RE_MTP_PLAIN.search(SELFTEST_LOG).group(1) == "128", "mtp_vs_plain parsed")
    expect(abs(float(RE_KLD.search(SELFTEST_LOG).group(1)) - 0.004) < 1e-12, "kld parsed")
    expect(len(RE_KSTAMP.findall(SELFTEST_LOG)) == 2, "device stamps counted")
    expect(RE_KWALL.search(SELFTEST_LOG) is not None, "wall window parsed")
    ce = RE_SOAK_CE.search(SELFTEST_LOG)
    expect(ce is not None and ce.group(2) == "0", "soak CE delta parsed")
    chunk = RE_SOAK_CHUNK.search(SELFTEST_LOG)
    expect(chunk is not None and chunk.group(3) == "0", "soak chunk window parsed")
    soak = RE_SOAK_CE.search("[SOAK gpu2 ab:cd:ef.0] umc CE delta=7")
    expect(soak.group(1) == "2", "soak parser keeps the index and drops the address")

    tmpdir = os.environ.get("TMPDIR") or "/tmp"
    good = os.path.join(tmpdir, "vj_universal_gate_selftest.log")
    empty = os.path.join(tmpdir, "vj_universal_gate_empty.log")
    bad = os.path.join(tmpdir, "vj_universal_gate_bad.log")
    try:
        with open(good, "w", encoding="utf-8") as f:
            f.write(SELFTEST_LOG)
        rep = Report()
        gate_parity(rep, good, 0.045)
        gate_umc(rep, good)
        gate_telemetry(rep, good, 2426.405, "profile(3 cards)", None)
        rows = {(r["phase"], r["name"]): r for r in rep.rows}
        expect(rows[("parity", "float 129/129")]["status"] == "PASS", "float parity passes on the fixture")
        expect(rows[("parity", "DP4A MTP-vs-plain")]["status"] == "PASS", "MTP-vs-plain passes")
        expect(rows[("parity", "KLD vs float")]["status"] == "PASS", "KLD passes")
        expect(rows[("umc", "gpu0")]["status"] == "PASS", "clean CE window passes")
        expect(rows[("telemetry", "dispatches/token")]["status"] == "PASS", "dispatch row passes")
        expect(rep.exit_code() == EXIT_PASS, "all-pass fixture exits 0")

        with open(empty, "w", encoding="utf-8") as f:
            f.write("nothing to see\n")
        rep2 = Report()
        gate_parity(rep2, empty, 0.045)
        gate_umc(rep2, empty)
        gate_telemetry(rep2, empty, None, "absent", None)
        expect(rep2.exit_code() == EXIT_SKIP, "empty log exits 2 (skip), never a fabricated pass")
        expect(all(r["status"] == "SKIP" for r in rep2.rows), "empty log produces only SKIP rows")

        with open(bad, "w", encoding="utf-8") as f:
            f.write("[BENCH tg128 raw M=1] 100.00 tok/s (10.00 ms/tok) | disp/tok=7 | vs_base=127/129 (first_diff=3)\n")
        rep3 = Report()
        gate_parity(rep3, bad, 0.045)
        expect(rep3.exit_code() == EXIT_FAIL, "wrong parity exits 1")
        expect(any("gate needs 129/129" in r["detail"] for r in rep3.rows), "parity failure names the rule")

        rep4 = Report()
        gate_telemetry(rep4, good, 2426.405, "profile(3 cards)", 2500.0)
        expect(any(r["name"] == "ceiling agreement" and r["status"] == "FAIL" for r in rep4.rows),
               "a ceiling that disagrees with the profile fails")
    finally:
        for p in (good, empty, bad):
            try:
                os.unlink(p)
            except OSError:
                pass

    if failures:
        print("selftest: FAIL (%d)" % len(failures))
        return EXIT_FAIL
    print("selftest: PASS")
    return EXIT_PASS


# --------------------------------------------------------------------------- main


def main(argv):
    ap = argparse.ArgumentParser(description="Offline universal-engine gate (no GPU, no device node).")
    ap.add_argument("--hsaco", action="append", default=[], help="code object to check (repeatable)")
    ap.add_argument("--isa-dir", help="directory whose code objects are all checked")
    ap.add_argument("--log", action="append", default=[], help="run/serve/bench/soak log to check (repeatable)")
    ap.add_argument("--hw-profile", help="hardware profile JSON for the calibrated ceiling")
    ap.add_argument("--class-default", default="auto", choices=("auto", "stream", "super"),
                    help="VGPR class for every kernel; auto uses the kernel name")
    ap.add_argument("--isa-scan", default=os.environ.get("VJ_ISA_SCAN", ""),
                    help="optional instruction-scan binary to cross-check the disassembly count")
    ap.add_argument("--kld-max", type=float, default=0.045, help="KLD ceiling against the float reference")
    ap.add_argument("--json", action="store_true", help="machine-readable summary")
    ap.add_argument("--selftest", action="store_true", help="run on synthetic fixtures and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    report = Report()
    shapes = list(args.hsaco)
    if args.isa_dir:
        try:
            shapes += sorted(os.path.join(args.isa_dir, n) for n in os.listdir(args.isa_dir)
                             if n.endswith(".hsaco"))
        except OSError as e:
            report.add("isa", "directory", "SKIP", "cannot list %s: %s" % (args.isa_dir, e))
    calibrated, label = load_calibrated_ceiling(report, args.hw_profile)
    if calibrated is None:
        calibrated, label = CALIBRATED_AGGREGATE_FALLBACK_GBS, "documented fallback"

    workdir = os.environ.get("TMPDIR") or "/tmp"
    if shapes:
        for path in shapes:
            if not os.path.isfile(path):
                report.add("isa", os.path.basename(path), "SKIP", "no such file")
                continue
            gate_code_object(report, path, workdir, args.class_default, args.isa_scan)
    else:
        report.add("isa", "code objects", "SKIP", "no code object given")

    if args.log:
        for path in args.log:
            gate_telemetry(report, path, calibrated, label, None)
            gate_umc(report, path)
            gate_parity(report, path, args.kld_max)
    else:
        for phase in ("telemetry", "umc", "parity"):
            report.add(phase, "input", "SKIP", "no log given")

    if args.json:
        report.print_json()
    else:
        report.print_text()
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
