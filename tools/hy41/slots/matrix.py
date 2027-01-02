#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check the native HY41 geometry against campaign allocator observations.
Run matrix.py CAMPAIGN REPLAY NEW_DIRECTORY. No card access or inference.
"""
import csv
import hashlib
import itertools
from pathlib import Path
import re
import subprocess
import sys

MIB = 1 << 20
SEEDS = (1229, 3509, 34019)
NAMES = ["scripted_overlap_steps", "state_B", "replicated_pack_B", "striped_pack_B",
         "tables_B", "staging_B", "writable_tails_B"] + [
             f"{mode}_r{r}_margin_B" for mode in ("replicated", "striped", "screen") for r in range(3)]


def require(value, message):
    if not value:
        raise ValueError(message)


def csv_rows(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(file, rows):
    with file.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def observed(file, context, kv):
    text = file.read_text()
    require(f"context {context}: packed cache {kv.lower()}" in text, "wrong calibration")
    matches = re.findall(r"^ROOM card (\d+): (\d+) bytes taken of the arena$", text, flags=re.M)
    require(len(matches) == 3 and sorted(i for i, _ in matches) == ["0", "1", "2"], "missing or duplicate rank")
    return [int(value) for _, value in sorted(matches)]


def cases(file):
    found = set()
    for row in csv_rows(file):
        n, c, prompt, output, share = (int(row[k]) for k in (
            "active_slots", "context_per_slot", "prompt_per_slot", "output_reserve", "prefix_shared_pct"))
        key = n, c, share
        require(row["pack"] == "hy41" and key not in found, "duplicate or wrong pack")
        require(int(row["total_context"]) == n * c and output == 4096 and prompt == c - output, "bad budget")
        kv = "Q8" if c <= 262144 else "Q5"
        require(kv == row["serial_cache"], "changed precision")
        found.add(key)
        yield n, c, prompt, output, share, kv
    require(found == {(n, c, share) for n, c, share in itertools.product(
        (1, 2, 4, 8), (262144, 524288, 1048576), (0, 50, 95)) if n > 1 or share == 0}, "missing cell")


def main(campaign, exe, out):
    r = campaign / "results"
    files = [campaign / "capacity.csv", r / "memory/screen.csv", r / "262144-stock.server",
             r / "1048576-overlay.server", exe, Path(__file__)]
    short, deep = observed(files[2], 262144, "Q8"), observed(files[3], 1048576, "Q5")
    require(files[3].read_text().count(" of 30772.0 MiB,") == 3, "unexpected deep arena")
    screen = {(int(x["context"]), x["kv"], int(x["slots"]), int(x["rank"])): x for x in csv_rows(files[1])}
    require(len(screen) == 72, "incomplete calibration table")
    cells = list(cases(files[0]))
    calibration = " ".join(map(str, short + deep + [30772 * MIB])) + "\n"
    args = []
    for n, c, prompt, output, share, kv in cells:
        for page, hot, width in itertools.product((64, 128, 256), (0, 32768), (4, 8, 16, 32)):
            if width < n:
                continue
            primary = page == 128 and hot == 0 and width == max(4, n)
            for seed in SEEDS if primary else [0]:
                args.append([n, c, prompt, output, share, page, hot, width, seed])
    # Additional diagonal: 250K prompt with 8192 reserved.
    args.extend([[n, 262144, 250000, 8192, 0, 128, 0, max(n, 4), SEEDS[0]] for n in (1, 2, 4, 8)])
    request = calibration + "".join(" ".join(map(str, row)) + "\n" for row in args)
    out.mkdir(exist_ok=False)
    (out / "replay.in").write_text(request)
    run = subprocess.run([exe], input=request, text=True, capture_output=True, check=False)
    (out / "replay.out").write_text(run.stdout)
    (out / "replay.err").write_text(run.stderr)
    run.check_returncode()
    rows, summary, controls = [], [], []
    for values, line in zip(args, run.stdout.splitlines(), strict=True):
        n, c, prompt, output, share, page, hot, width, seed = values
        kv = "Q8" if c == 262144 else "Q5"
        d = dict(zip(NAMES, map(int, line.split()), strict=True))
        require(d["scripted_overlap_steps"] == (output if seed else 0), "unverified scripted overlap")
        rec = 2376 if kv == "Q8" else 1608
        pools, grain, mirror = c // 4 - 512, page // 4, hot // 4
        stride = mirror + ((pools - mirror + 3 * grain - 1) // (3 * grain)) * grain
        require(d["striped_pack_B"] == 12 * ((stride * rec + 255) // 256 * 256), "stripe size")
        for rank in range(3):
            old = screen[c, kv, n, rank]
            require(int(old["private_B"]) == d["state_B"] and int(old["packed_B"]) == d["replicated_pack_B"],
                    "slot size mismatch")
            delta = short[rank] - int(screen[c, kv, 1, rank]["need_B"]) if c == 262144 else 0
            gap = int(old["margin_B"]) - delta
            require(gap == d[f"replicated_r{rank}_margin_B"], "replicated calibration")
            gap += n * (int(old["packed_B"]) - d["striped_pack_B"])
            require(gap == d[f"striped_r{rank}_margin_B"], "striped calibration")
            require(gap - d["tables_B"] - d["staging_B"] - d["writable_tails_B"] ==
                    d[f"screen_r{rank}_margin_B"], "staging accounting")
        fields = ["active_slots", "context_per_slot", "prompt_per_slot", "output_reserve", "prefix_shared_pct",
                  "page_tokens", "replicated_far_tokens", "row_budget", "scripted_seed"]
        data = dict(zip(fields, values, strict=True))
        data.update(serial_cache=kv, **d)
        for mode in ("replicated", "striped", "screen"):
            data[mode + "_margin_MiB"] = round(min(d[f"{mode}_r{rank}_margin_B"] for rank in range(3))/MIB, 3)
        data["geometry"] = "anchored" if c != 524288 else "projected_from_deep"
        data["kernel_rows"] = "within_native_width" if width <= 4 else "requires_wider_backend"
        data["device"] = "unverified" if min(d[f"screen_r{i}_margin_B"] for i in range(3)) >= 0 else "over_budget"
        if output == 8192:
            controls.append(data)
        else:
            rows.append(data)
            if seed == SEEDS[0]:
                summary.append(data)
    require(len(summary) == 30, "missing projection")
    write_csv(out / "capacity.csv", summary)
    write_csv(out / "sweep.csv", rows)
    write_csv(out / "additional.csv", controls)
    with (out / "inputs.sha256").open("x") as hashes:
        for source in files:
            hashes.write(hashlib.sha256(source.read_bytes()).hexdigest() + "  " + str(source.absolute()) + "\n")
    print("cells", len(summary), "variant rows", len(rows), "scripted seeds", SEEDS)
    print("n context replicated_MiB striped_MiB with_costs_MiB device")
    for x in summary:
        if x["prefix_shared_pct"] == 0:
            print(*(x[k] for k in ("active_slots", "context_per_slot", "replicated_margin_MiB",
                                    "striped_margin_MiB", "screen_margin_MiB", "device")))
    print("CPU only. No device residency, numerical output, or throughput claim.")


if __name__ == "__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
