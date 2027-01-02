"""Close every bottleneck-table run that is still dirty, with an honest one-line verdict.

Reads the run's output.log: if the ggml harness printed a data row for the type, the row is recorded as
a reference number (these arms are reference-only after the Strata-only decision); otherwise the run is
closed as VOID with the reason that stopped it.
"""
import glob
import json
import re
import subprocess

ROW = re.compile(r"^\|\s*([A-Za-z0-9_]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
                 re.M)
REASONS = {
    "t5-buft": "the furnace fork's repack buffer type aborts in libggml-hip on a decode-shaped MUL_MAT (recorded in 20261109T1413Z-d476e7-t5-buft-q3_k-on), so the repacked kernel could not be measured",
    "t1-fmt": "ggml_quantize_chunk aborts on IQ2_XS without an importance matrix (fixed by dropping that type in the next attempt)",
    "t7-spec0": "the engine refuses --spec 0 on a native IQ pack (needs T >= 2)",
    "t7-spec1": "the engine refuses --spec 1 on a native IQ pack (needs T >= 2)",
    "profiled-decode": "the container's rocprofv3 produced a 0-byte trace; the working profile is 20261109T1423Z-d476e7-t4-profiled-host",
}


def verdict_for(rid, log):
    text = open(log, errors="replace").read() if glob.glob(log) else ""
    rows = ROW.findall(text)
    for key, why in REASONS.items():
        if key in rid:
            return why, rows
    return "", rows


def main():
    dirty = set()
    out = subprocess.run(["python3", "scripts/bench_record.py", "audit"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        m = re.match(r"^RUN (\S+):", line)
        if m:
            dirty.add(m.group(1))
    for rid in sorted(dirty):
        log = f"results/runs/{rid}/output.log"
        why, rows = verdict_for(rid, log)
        kv = []
        if rows:
            t, bpw, us, gbs, gfl, nsw = rows[0]
            kv = [f"{t.lower()}_us={us}", f"{t.lower()}_gbs={gbs}", f"{t.lower()}_ns_per_weight={nsw}"]
        if rows:
            verdict = (f"REFERENCE ONLY (Strata-only decision): {t} matvec {us} us at {bpw} bpw, {gbs} GB/s. "
                       + (why or ""))
        else:
            verdict = "VOID - " + (why or "no data produced by this attempt")
        cmd = ["python3", "scripts/bench_record.py", "result", "--id", rid] + kv + ["--verdict", verdict]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(rid, "->", (r.stdout or r.stderr).strip().splitlines()[-1][:100] if (r.stdout or r.stderr).strip() else "")


if __name__ == "__main__":
    main()
