#!/usr/bin/env python3
"""Parse the engine's per-request lines of one bottleneck-table arm and record them on the run.

Line shape (strata serve):
  strata serve: prompt 4095 tokens = 0 reused + 4095 read in 13509 ms (303.1 tok/s), 64 generated
  in 11887 ms (5.4 tok/s), drafts accepted 37 of 55, 1 checkpoints

Four lines per arm (R1/R2 of pair 1, then pair 2). Results are recorded as
decode_tps_r{1,2}_p{1,2}, prefill_tps_r{1,2}_p{1,2}, ctx_read_*, mtp_accept_*, repeated every turn.
"""
import json
import re
import subprocess
import sys

LINE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([0-9.]+) tok/s\), drafts accepted (\d+) of (\d+)")
TURN = ("r1_p1", "r2_p1", "r1_p2", "r2_p2")


def main(run_id, lines_path, label):
    src = [m for m in (LINE.search(l) for l in open(lines_path)) if m]
    kv, notes = [], []
    if not src:
        notes.append("no engine prompt lines parsed; results left empty")
    for name, m in zip(TURN, src):
        prompt_n, reused, read_n, pre_ms, pre_tps, gen_n, gen_ms, gen_tps, acc, acc_of = m.groups()
        kv += [f"decode_tps_{name}={gen_tps}", f"prefill_tps_{name}={pre_tps}",
               f"ctx_read_{name}={prompt_n}", f"reused_{name}={reused}",
               f"generated_{name}={gen_n}"]
        if int(acc_of):
            kv.append(f"mtp_accept_{name}={float(acc) / float(acc_of):.3f}")
    kv.append("turn=cold_first_then_warm")
    kv.append(f"repeats={len(src) // 2}")
    verdict = (f"SMOKE screen arm {label}: "
               + (f"warm decode {max((float(LINE.search(l).group(8)) for l in open(lines_path).readlines() if LINE.search(l)), default=0):.2f} t/s"
                  if src else "no data")
               + ". Speed is indicative only; a full gate (32K depth, more repeats, correctness) is required for any arm that clears the 5 % screen bar")
    cmd = ["python3", "scripts/bench_record.py", "result", "--id", run_id] + kv + [
        "--correctness", "not gated at screen stage: arm outputs are in results/fix0-" + label + "-p{1,2}.json",
        "--verdict", verdict]
    if notes:
        cmd += ["--note", "; ".join(notes)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    print((out.stdout or out.stderr).strip().splitlines()[-1] if (out.stdout or out.stderr).strip() else "result: no output")
    if out.returncode:
        sys.exit(out.returncode)


if __name__ == "__main__":
    main(*sys.argv[1:4])
