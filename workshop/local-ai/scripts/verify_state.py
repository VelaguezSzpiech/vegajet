#!/usr/bin/env python3
"""Verify the state claimed at the end of the triage/unlock session.

Checks the triage report, the preserved harness, the corrected documents, the
ab_compare admissibility gate (by exit code on three real pairs), and the staged
gpu-unlock installation. Prints VERIFY OK or a list of failures.

Exit 0 = everything holds. Safe to run at any time: reads only, no GPU work.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def check(cond: bool, label: str, failures: list[str]) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {label}")
    if not cond:
        failures.append(label)


def compare_code(a: str, b: str) -> int:
    """Run ab_compare.py on two arm bases and return its exit code."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/ab_compare.py"),
         str(ROOT / "results" / a), str(ROOT / "results" / b)],
        capture_output=True, text=True,
    )
    return r.returncode


def main() -> int:
    failures: list[str] = []

    print("triage report")
    report = ROOT / "results/opus-triage-next-actions.md"
    check(report.exists(), "results/opus-triage-next-actions.md exists", failures)
    if report.exists():
        t = read("results/opus-triage-next-actions.md")
        check(len(t.splitlines()) >= 250, f"report length {len(t.splitlines())} >= 250", failures)
        check("## 2. Verdict table" in t, "verdict table section present", failures)
        check("### Action 5" in t, "five actions present", failures)
        check("/tmp/mi50-flash-test.py" not in t, "report commands point at scripts/, not /tmp", failures)

    print("harness preserved")
    check((ROOT / "scripts/mi50-flash-test.py").exists(), "scripts/mi50-flash-test.py", failures)
    for extra in ("mi50-audit-graphs.py", "mi50-audit-profile.py", "mi50-audit-vllm-test.py"):
        check((ROOT / "scripts" / extra).exists(), f"scripts/{extra}", failures)

    print("ab_compare gate")
    src = read("scripts/ab_compare.py")
    check("sclk lo/med/hi" in src, "prints sclk range", failures)
    check("power match" in src, "prints power match", failures)
    check("GATE: NOT ADMISSIBLE" in src and "GATE: INCONCLUSIVE" in src,
          "has both gate verdicts", failures)
    codes = {
        "8K MTP (admissible)": compare_code(
            "flash-20261108-163433-control-nodraft-10k",
            "flash-20261108-171855-mtp-n3-10k"),
        "68K MTP (admissible)": compare_code(
            "flash-20261108-173543-lean68k-nodraft-ctrl",
            "flash-20261108-172909-mtp-n3-68k"),
        "graph null (inconclusive)": compare_code(
            "flash-20261108-170309-graph-on-8k",
            "flash-20261108-170518-graph-off-8k"),
    }
    print(f"       exit codes: {codes}")
    check(codes["8K MTP (admissible)"] == 0, "8K MTP pair returns 0", failures)
    check(codes["68K MTP (admissible)"] == 0, "68K MTP pair returns 0", failures)
    check(codes["graph null (inconclusive)"] == 4, "graph pair returns 4 (inconclusive)", failures)

    print("documents corrected")
    bm = read("results/benchmarks.md")
    check("RETRACTED (2026-11-08)" in bm and "off at ≥68K" in bm,
          "68K MTP rule shown as retracted", failures)
    dig = read("results/mi50-findings-digest.md")
    check("+72.5…+83.0 % at 68K" in dig, "digest carries the 68K MTP result", failures)
    check("gpu_unlock.targets=<pci-43>" in dig, "digest records the unlock staging", failures)
    corp = read("results/community-mi50-corpus.md")
    check("does NOT have ~6.5 GB free" in corp, "3070 VRAM claim corrected", failures)
    check("is **CLOSED**" in corp, "PR #29523 status corrected", failures)

    print("gpu-unlock staged")
    dkms = subprocess.run(["dkms", "status"], capture_output=True, text=True).stdout
    check("gpu-unlock/2.0.0" in dkms and "installed" in dkms, "dkms module installed", failures)
    fw = ROOT.parent / ".."
    fwpath = Path("/usr/lib/firmware/gpu-unlock/610.43.03/gsp_ga10x.bin")
    check(fwpath.exists(), "GA10x GSP firmware installed", failures)
    grub = subprocess.run(["sudo", "-n", "grep", "-c", "gpu_unlock.targets=<pci-43>",
                           "/boot/grub/grub.cfg"], capture_output=True, text=True)
    check(grub.stdout.strip().isdigit() and int(grub.stdout.strip()) >= 1,
          f"grub.cfg opt-in entries: {grub.stdout.strip() or 'none'}", failures)
    initrd = subprocess.run(["lsinitramfs", f"/boot/initrd.img-{subprocess.run(['uname','-r'],capture_output=True,text=True).stdout.strip()}"],
                            capture_output=True, text=True)
    check("gpu_unlock.ko" in initrd.stdout, "module present in initramfs", failures)
    check(Path("$HOME/.omp/reports/2026-11-08-1805-opus-triage-doc-artifact-contradictions.md").exists(),
          "triage issue log saved", failures)

    print()
    print("VERIFY OK" if not failures else "VERIFY FAIL " + str(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
