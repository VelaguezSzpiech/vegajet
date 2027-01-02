"""Bottleneck test 3/6: summarise per-disk read rates and GPU activity over a run's telemetry,
so the storage arms can be compared on the same window (decode seconds only are hard to isolate
from a 1 s sampler, so the whole run and the max are both reported)."""
import csv
import sys
import statistics

COLS = ("nvme2n1_read_mbs", "sdc_read_mbs", "sdd_read_mbs", "nvme0n1_read_mbs",
        "amd0_gfx_act_pct", "amd0_umc_pct", "amd0_busy_pct", "amd0_sclk_mhz", "amd0_mclk_mhz",
        "amd0_junction_c", "amd0_power_w")


def main(paths):
    for p in paths:
        rows = list(csv.DictReader(open(p)))
        print(f"== {p}  samples={len(rows)}")
        for c in COLS:
            if c not in rows[0]:
                continue
            vals = []
            for r in rows:
                try:
                    vals.append(float(r[c]))
                except (TypeError, ValueError):
                    pass
            if not vals:
                continue
            nz = sum(1 for v in vals if v > 0.5)
            print(f"   {c:20s} n={len(vals):5d} nonzero={nz:5d} median={statistics.median(vals):9.1f} "
                  f"p95={sorted(vals)[int(0.95 * (len(vals) - 1))]:9.1f} max={max(vals):9.1f} "
                  f"sum={sum(vals) / 1000:8.1f}GB" if c.endswith("_mbs") else
                  f"   {c:20s} n={len(vals):5d} nonzero={nz:5d} median={statistics.median(vals):9.1f} "
                  f"p95={sorted(vals)[int(0.95 * (len(vals) - 1))]:9.1f} max={max(vals):9.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
