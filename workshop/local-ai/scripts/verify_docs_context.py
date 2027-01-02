#!/usr/bin/env python3
"""Verify the full-context research was actually written into the corpus.

Checks Part 18 of the corpus, the digest's envelope section, and research-log
entries Q115-Q118. Prints DOCS OK or the failing checks. Exit 0 = clean.

Motivation: inline `python3 -c` checks that embed unicode and backticks could not
be matched against the declared command, so the assertions live in a file.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def main() -> int:
    corp = load("results/community-mi50-corpus.md")
    dig = load("results/mi50-findings-digest.md")
    log = load("results/research-log-mi50.md")
    rollup = load("results/findings-rollup.md")

    checks = {
        "part18": (
            "Part 18" in corp
            and "## 87. The exchange rate" in corp
            and "## 90. Verdict on 250 K" in corp
        ),
        "exchange_rate_heading": "22,000\u201341,000 tokens of context" in corp,
        "exchange_rate_values": "~21,900" in corp and "~40,800" in corp,
        "ncmoe_256k_row": "| **262,144** (256K), no draft | ~3.0 GiB | ~5 | 11 |" in corp,
        "ncmoe_256k_mtp_row": "| **262,144 + MTP** | ~5.8 GiB | ~9 | **15** |" in corp,
        "ncmoe_prose": "`-ncmoe` 11 (no draft) or ~15 (with MTP)" in corp,
        "prefill_cost": "20 minutes" in corp and "114,688" in corp,
        "lazy_load_fix": (
            "--load-mode none --lazy-mode off" in corp
            and "--load-mode none --lazy-mode off" in dig
        ),
        "fork_lead": "Martin1701/MI50-llama.cpp" in corp and "90 % retained to 64 K" in corp,
        "digest_envelope": "Full-context envelope on one MI50" in dig,
        "log_q115_q118": all(f"**Q{n}**" in log for n in (115, 116, 117, 118)),
        "part19": "Part 19" in corp and "## 91." in corp and "## 95." in corp,
        "steady_state_numbers": "68,267" in corp and "1.2 s" in corp and "313 s" in corp,
        "invalidation_table": "f_keep = 0.186" in corp and "hybrid/recurrent memory" in corp,
        "cache_reuse_warning": "--cache-reuse" in corp and "does not work" in corp,
        "id_slot_trade": "id_slot" in corp and "mutually exclusive" in dig,
        "digest_cost_model": "the real cost model" in dig,
        "log_q119_q120": all(f"**Q{n}**" in log for n in (119, 120)),
        "rollup_f60": rollup.count("\n## F") >= 60,
        "f53_measured": "under MTP, KV type does not matter" in rollup,
        "f54_unlock_verified": "68.40 TFLOPS" in rollup,
        "f56_kvmem": "32 K GPU window" in rollup,
        "f58_plan": "The practical full-context plan for our box" in rollup,
        "f60_recipe": "The full-context recipe for this box" in rollup,
        "f61_prior_art": "Prior-art inventory" in rollup and "ADOPT before INVENT" in rollup,
        "f62_rocblas": "The gfx906 rocBLAS gap is on the *host*" in rollup,
        "f63_udq2_retraction": "UD-Q2_K_XL` is **not** a broken download" in rollup,
        "f64_reproducibility": "byte-identical flags" in rollup and "19.9 GiB" in rollup,
        "f64b_cache_ruled_out": "Cache/NVMe is **ruled out**" in rollup,
        "f67_mtp_kv_oom": "MTP n3 at 68 K **requires q8_0 KV**" in rollup,
        "q_count": len(re.findall(r"^\*\*Q\d+\*\*", log, re.M)),
    }

    failures = [k for k, v in checks.items() if v is False]
    print("CHECKS", checks)
    print("DOCS OK" if not failures else "DOCS FAIL " + str(failures))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
