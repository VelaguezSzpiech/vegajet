#!/usr/bin/env python3
"""Audit GOLDEN.md and re-verify its live facts on this machine (read-only, never loads the GPU).

Usage: python3 scripts/golden_check.py            (no options; any argument prints this help)

Structure: every `| G-…` row has a unique id; fact tables have 5 cells, the proven-false table 4; a YYYY-MM-DD
proof date; a check of `live:<name>` or `manual`; non-empty evidence; every backticked repo$HOME path in
the evidence exists (a `:N` or `:N-M` line suffix is allowed); every `§"heading"` appears in the nearest preceding
cited file.
Live: each `live:<name>` row runs the matching c_<name> check below. A FAIL means the fact is stale. Re-prove it,
then add a replacement row and retire the old one (GOLDEN.md rules 2-3). Never weaken a check to pass.
Exit 0 only when everything passes.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "GOLDEN.md"
HOME = Path.home()
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")


def rd(p, d=None):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return d


def sh(*cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def mi50s():
    return [d for d in sorted(Path("/sys/bus/pci/devices").iterdir())
            if rd(d / "vendor") == "0x1002" and rd(d / "device") == "0x66a1"]


def amd_hwmon(d):
    return next(iter(sorted(d.glob("hwmon/hwmon*"))), None)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------- live checks (one per `live:` name in GOLDEN.md) ----------

def c_mi50_identity():
    # G-HW-01 (2026-12-01, supersedes 2026-11-15 two-card row): three MI50s since the
    # 2026-11-26 bring-up, identified by unique_id, all on VBIOS 113-D1631700-111, 32 GiB each.
    want = {"<pci-0c>": "<machine-id>", "<pci-45>": "215628c173497dd3",
            "<pci-48>": "<machine-id>"}
    ds = mi50s()
    if not ds:
        return False, "no 1002:66a1 device"
    got = {d.name: rd(d / "unique_id") for d in ds}
    obs = "; ".join(f"{d.name} uid={rd(d/'unique_id')} vbios={rd(d/'vbios_version')} vram={rd(d/'mem_info_vram_total')}" for d in ds)
    return (got == want
            and all(rd(d / "vbios_version") == "113-D1631700-111" and rd(d / "mem_info_vram_total") == "34342961152" for d in ds)), obs


def c_mi50_root_link():
    # G-HW-02 (2026-11-15): <pci-45> -> root 40:01.3 Gen3 x8; <pci-48> -> root 40:03.1 Gen3 x16.
    exp = {"<pci-45>": ("<pci-40>", "8"), "<pci-48>": ("<pci-40>", "16")}
    ds = {d.name: d for d in mi50s()}
    obs = []
    ok = True
    for name, (root_bdf, width) in exp.items():
        d = ds.get(name)
        if d is None:
            return False, f"missing {name}"
        parts = [p for p in Path(d.resolve()).parts if BDF.fullmatch(p)]
        root = Path("/sys/bus/pci/devices") / parts[0]
        sp, wd = rd(root / "current_link_speed"), rd(root / "current_link_width")
        obs.append(f"{name} root {parts[0]} {sp} x{wd}")
        ok = ok and parts[0] == root_bdf and sp.startswith("8.0 GT/s") and wd == width
    return ok, "; ".join(obs)


def c_rtx3070_present():
    out = sh("nvidia-smi", "--query-gpu=name,pci.bus_id,memory.total,power.default_limit,display_active",
             "--format=csv,noheader,nounits")
    f = [x.strip() for x in out.split(",")]
    ok = len(f) == 5 and "3070" in f[0] and f[1].endswith("<pci-09>") and f[2] == "8192" and f[3].startswith("240") \
        and f[4] == "Enabled"
    return ok, out


def c_tctl_offset():
    out = sh("sensors", "k10temp-pci-00c3")
    t = dict(re.findall(r"^(Tctl|Tdie):\s*\+([\d.]+)", out, re.M))
    gov = {rd(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor")}
    cpus = len(list(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")))
    nodes = len(list(Path("/sys/devices/system/node").glob("node[0-9]*")))
    if len(t) < 2:
        return False, out[:120]
    off = float(t["Tctl"]) - float(t["Tdie"])
    return (abs(off - 27) <= 1.0 and gov == {"performance"} and cpus == 24 and nodes == 1), \
        f"Tctl-Tdie={off:.1f} governors={sorted(gov)} cpus={cpus} numa_nodes={nodes}"


def c_ram_total():
    kb = int(re.search(r"MemTotal:\s+(\d+)", rd("/proc/meminfo")).group(1))
    gib = kb / 2**20
    dmi = sh("sudo", "-n", "dmidecode", "-t", "17")
    sizes = sorted(int(x) for x in re.findall(r"^\s+Size: (\d+) GB", dmi, re.M))
    empty = len(re.findall(r"^\s+Size: No Module Installed", dmi, re.M))
    ok = 62 <= gib <= 63.5 and (not dmi or (sizes == [8, 8, 8, 8, 16, 16] and empty == 2))
    return ok, f"{gib:.2f} GiB; DIMMs {sizes or '(dmidecode unavailable)'} empty={empty}"


def c_mntd_ntfs():
    src, fs = (sh("findmnt", "-no", "SOURCE,FSTYPE", "-T", "$MNT/d").split() + ["", ""])[:2]
    parent = sh("lsblk", "-no", "PKNAME", src).strip() if src else ""
    model = sh("lsblk", "-dno", "MODEL", f"/dev/{parent}") if parent else ""
    root_src = sh("findmnt", "-no", "SOURCE", "/")
    return (fs == "ntfs3" and "KXG60ZNV256G" in model and not root_src.startswith(src[:-1] if src else "/dev/none")
            and root_src.startswith("/dev/nvme0n1")), f"$MNT/d={src} {fs} model={model.strip()} /={root_src}"


def c_rocm_no_gfx906():
    v = rd("/opt/rocm/.info/version", "")
    lib = Path("/opt/rocm/lib/rocblas/library")
    n = len(list(lib.glob("*gfx906*"))) if lib.is_dir() else -1
    return v.startswith("6.4.1") and n == 0, f"host ROCm {v}; gfx906 rocBLAS files={n}"


def c_guard_active():
    a, e = sh("systemctl", "is-active", "mi50-guard"), sh("systemctl", "is-enabled", "mi50-guard")
    hb = ROOT / "run" / "heartbeat"
    age = time.time() - hb.stat().st_mtime if hb.exists() else 1e9
    pids = [l.split()[0] for l in sh("pgrep", "-af", "python3.*scripts/guard.py").splitlines()]
    return (a == "active" and e == "enabled" and age < 120 and len(pids) == 1), \
        f"{a}/{e} heartbeat {age:.0f}s guard.py processes={len(pids)}"


def _policy_w():
    try:
        for line in open("/etc/workstation/gpu-power.conf", encoding="utf-8"):
            k, _, v = line.split("#", 1)[0].strip().partition("=")
            if k == "MI50_POWER_CAP_W" and v.strip().isdigit():
                return int(v)
    except OSError:
        pass
    return 200  # policy file unreadable: the owner policy (200 W per MI50, 1200 W PSU)


def c_cap_policy():
    # G-SF-07: mi50-autosetup.service sets the policy value (200 W per MI50 on the 1200 W PSU since
    # 2026-12-05) at boot in both pp_table and power1_cap, so power1_cap, _default and _max all read
    # 200 W on every card. (SUPERSEDED: 150 W with three cards on the 1000 W PSU, 175 W from 2026-12-04.)
    # mi50-power-cap.service is disabled; its helper stays as a manual tool.
    obs, ok, W = [], True, _policy_w()   # policy value: /etc/workstation/gpu-power.conf (200 W since 2026-12-05)
    for d in mi50s():
        h = amd_hwmon(d)
        cap, default, mx = (int(rd(h / f, "0")) / 1e6 for f in ("power1_cap", "power1_cap_default", "power1_cap_max"))
        obs.append(f"{d.name[5:7]} cap/default/max {cap:.0f}/{default:.0f}/{mx:.0f} W")
        ok = ok and cap == W and default == W and mx == W
    unit_en = sh("systemctl", "is-enabled", "mi50-autosetup")
    unit_res = sh("systemctl", "show", "-p", "Result", "--value", "mi50-autosetup")
    ok = ok and len(obs) == 3 and unit_en == "enabled" and unit_res == "success"
    return ok, f"{'; '.join(obs)}; policy {W} W; mi50-autosetup {unit_en}/{unit_res}"


def c_fan_curve_owner():
    # G-SF-18 (2026-11-14, supersedes G-SF-16's owner claim): vifted.service is the live pwm4
    # writer ( CoolerControl and mi50-fan-curve inactive ). Safety properties unchanged:
    # exactly one active writer, blower spinning, no CoolerControl fan4 profile assigned.
    owner = sh("systemctl", "is-active", "vifted")
    cc_owner = sh("systemctl", "is-active", "coolercontrold")
    legacy = sh("systemctl", "is-active", "mi50-fan-curve")
    m1, m2 = sh("systemctl", "is-enabled", "gpu-fan-curve"), sh("systemctl", "is-enabled", "fanpin-it8792-pwm2")
    chips = [h for h in Path("/sys/class/hwmon").glob("hwmon*") if rd(h / "name") == "it8686"]
    if len(chips) != 1:
        return False, f"expected one it8686, found {len(chips)}"
    h = chips[0]
    rpm = int(rd(h / "fan4_input", "0"))
    pwm = int(rd(h / "pwm4", "0"))
    en = rd(h / "pwm4_enable")
    manual = en == "1" or (en == "0" and pwm == 255)   # it87 reports enable 0 for a manual 255 (hardware full speed)
    # no second writer: CoolerControl must leave it8686 fan4 unmanaged (profile_uid "0")
    cc = sh("sudo", "-n", "grep", "-A1", "device-settings.fa49f4645cba12961942172e0455e53675b4adbc2ed077a740863e40266e9803",
            "/etc/coolercontrol/config.toml")
    unmanaged = 'fan4 = { profile_uid = "0" }' in cc
    curve = rd(Path("/usr/local/sbin/mi50-fan-curve"), "")
    cfg = "CURVE = ((45.0, 46.0), (60.0, 100.0))" in curve and "BUSY_PCT, BUSY_HOLD_S = 10, 30.0" in curve
    # vifted varies duty with load (G-SF-18: no fixed duty is a stable fact), so the
    # assertion is: vifted active, CoolerControl + mi50-fan-curve inactive (no second
    # writer), blower spinning (>=500 RPM), manual enable, no CoolerControl fan4 profile.
    ok = (owner == "active" and cc_owner == "inactive" and legacy == "inactive"
          and m1 == m2 == "masked" and manual and rpm >= 500 and unmanaged)
    return ok, (f"vifted={owner} coolercontrold={cc_owner} mi50-fan-curve={legacy}; fan4={rpm}RPM pwm4={pwm} enable={en}; "
                f"CoolerControl fan4 unmanaged={unmanaged}; legacy masks={m1}/{m2}")


def c_llama_mtp_gate():
    src = rd(HOME / "src/llama.cpp/src/llama-model.cpp", "")
    com = rd(HOME / "src/llama.cpp/common/common.cpp", "")
    gate = "if (!ml.load_mtp)" in src
    wire = re.search(r"mparams\.load_mtp\s*=.*COMMON_SPECULATIVE_TYPE_DRAFT_MTP", com) is not None
    return gate and wire, f"TENSOR_SKIP gate={gate}; load_mtp set only by draft-mtp={wire}"


def c_strata_qwen35_excluded():
    t = rd(HOME / "src/strata-0.2.12/CMakeLists.txt", "")
    src = re.search(r"if\(NOT STRATA_HIP_GFX906\)\s*\n\s*add_library\(strata_qwen35", t) is not None
    built = list((HOME / "src/strata-0.2.12/build-gfx906").glob("**/libstrata_qwen35.a"))
    return src and not built, f"cmake guard={src}; libstrata_qwen35.a in build-gfx906={len(built)}"


def c_strata_ornith_shas():
    want = {"strata-ornith-9986": ("f96dd5ef", "4280e6f"), "strata-ornith-split-git": ("19d451c4", "9fb41ef"),
            "strata-ornith-perf": ("bfb3664e", "826c13f")}
    obs, ok = [], True
    for d, (pre, commit) in want.items():
        p = HOME / "src" / d / "build-gfx906" / "strata"
        got = sha(p)[:8] if p.exists() else "missing"
        head = sh("git", "-C", str(HOME / "src" / d), "rev-parse", "--short=7", "HEAD")
        obs.append(f"{d}={got}@{head}")
        ok &= got == pre and head.startswith(commit)
    return ok, " ".join(obs)


def c_ornith_file_ok():
    d = Path("$MNT/d/LocalAI/models/ornith122b-iq3xxs-b")
    want = {"Ornith-1.5-122B-IQ3_XXS-B-00001-of-00002.gguf": 29758723776,
            "Ornith-1.5-122B-IQ3_XXS-B-00002-of-00002.gguf": 21947390752}
    obs, ok = [], True
    for name, size in want.items():
        f = d / name
        got = f.stat().st_size if f.exists() else -1
        mark = (d / (name + ".ok")).exists()
        ok &= got == size and mark
        obs.append(f"{name[-14:]} {got} ok={mark}")
    return ok, "; ".join(obs)


CHECKS = {k[2:]: v for k, v in dict(globals()).items() if k.startswith("c_")}
PATH_RE = re.compile(r"`((?:~/|/|results/|scripts/|docs/|run/|[A-Z][A-Z-]+\.md)[^`\s]*?)(?::\d+(?:-\d+)?)?`")


def check_evidence(ln, gid, ev, problems):
    last_file = None
    for m in re.finditer(r"§\"([^\"]+)\"|" + PATH_RE.pattern, ev):
        if m.group(1):  # a heading: must occur in the nearest preceding cited file
            if last_file and last_file.is_file() and m.group(1) not in last_file.read_text(errors="replace"):
                problems.append(f"L{ln} {gid}: heading not found in {last_file.name}: {m.group(1)}")
            continue
        p = m.group(2)
        if "…" in p or "*" in p or p.startswith("/sys") or p.startswith("/proc"):
            continue
        path = Path(p.replace("~/", f"{HOME}/", 1)) if p.startswith("~/") else (Path(p) if p.startswith("/") else ROOT / p)
        if not path.exists():
            problems.append(f"L{ln} {gid}: evidence path missing: {p}")
            last_file = None
        else:
            last_file = path


def main() -> int:
    if len(sys.argv) > 1:
        print(__doc__)
        return 0
    text = GOLD.read_text(encoding="utf-8")
    problems, seen, live = [], set(), []
    for ln, line in enumerate(text.splitlines(), 1):
        if not line.startswith("| G-"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|(?=(?:[^`]*`[^`]*`)*[^`]*$)", line.strip().strip("|"))]
        gid = cells[0]
        if gid in seen:
            problems.append(f"L{ln} duplicate id {gid}")
        seen.add(gid)
        is_false = gid.startswith("G-NO-")
        if len(cells) != (4 if is_false else 5):
            problems.append(f"L{ln} {gid}: expected {4 if is_false else 5} cells, got {len(cells)}")
            continue
        ev = cells[-1] if is_false else cells[2]
        if not is_false:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", cells[3]):
                problems.append(f"L{ln} {gid}: proof date '{cells[3]}' not YYYY-MM-DD")
            chk = cells[4]
            if chk.startswith("live:"):
                live.append((gid, chk[5:]))
            elif chk != "manual":
                problems.append(f"L{ln} {gid}: check must be live:<name> or manual")
        if not ev:
            problems.append(f"L{ln} {gid}: empty evidence")
        check_evidence(ln, gid, ev, problems)
    fails = 0
    for gid, name in live:
        fn = CHECKS.get(name)
        if not fn:
            problems.append(f"{gid}: unknown live check {name}")
            continue
        try:
            ok, obs = fn()
        except Exception as e:  # a crashing check is a failing check
            ok, obs = False, f"error: {type(e).__name__}: {e}"
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {gid:9} {name:24} {obs}")
    for p in problems:
        print("STRUCT", p)
    print(f"rows={len(seen)} live={len(live)} live_fail={fails} struct_problems={len(problems)}")
    print("GOLDEN OK" if not fails and not problems else "GOLDEN STALE")
    return 0 if not fails and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
