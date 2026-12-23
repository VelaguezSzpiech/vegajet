#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU self-check of DS4.1 --dump-logits: the C++ test_ds41_logits_dump writer output is read by eval/kld.py and
scored end-to-end (identical dump -> 0 KLD, shifted dump -> positive KLD, threshold pass/fail)."""
import math
import sys
from pathlib import Path


def main():
    repo = Path(sys.argv[1])
    dump_dir = Path(sys.argv[2])
    sys.path.insert(0, str(repo))
    from eval import kld

    ref = kld.load_dump(str(dump_dir / "ref.vjlg"))
    cand = kld.load_dump(str(dump_dir / "cand.vjlg"))
    same = kld.load_dump(str(dump_dir / "same.vjlg"))
    assert len(ref) == 4 and len(cand) == 4 and len(same) == 4, (len(ref), len(cand), len(same))
    assert [r["id"] for r in ref] == ["vjlg#%d" % i for i in range(4)]
    assert all(len(r["logits"]) == 257 for r in ref), "VJLG row width"
    assert all(r["position"] == i for i, r in enumerate(ref))

    ident = kld.compare_dumps(ref, same)
    assert ident["schema"] == "vegajet.kld.v1" and ident["n_positions"] == 4
    assert ident["mean_kld"] == 0.0 and ident["top1_agreement"] == 1.0, ident

    diff = kld.compare_dumps(ref, cand)
    assert diff["schema"] == "vegajet.kld.v1" and diff["n_positions"] == 4
    assert math.isfinite(diff["mean_kld"]) and diff["mean_kld"] > 1e-4, diff
    assert diff["mean_kld_bits"] > 0.0 and diff["max_kld"] >= diff["mean_kld"] > 0.0
    assert kld.run_kld(str(dump_dir / "ref.vjlg"), str(dump_dir / "cand.vjlg"), threshold=1.0)["pass"] is True
    assert kld.run_kld(str(dump_dir / "ref.vjlg"), str(dump_dir / "cand.vjlg"), threshold=0.0)["pass"] is False
    assert kld.run_kld(str(dump_dir / "ref.vjlg"), str(dump_dir / "same.vjlg"), threshold=1e-9)["pass"] is True
    print("test_ds41_logits_dump_kld: OK (self=0, cand mean_kld=%.6f, top1=%.3f)" %
          (diff["mean_kld"], diff["top1_agreement"]))


if __name__ == "__main__":
    main()
