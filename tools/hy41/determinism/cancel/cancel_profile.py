# SPDX-License-Identifier: AGPL-3.0-only
"""Caller-side policy for the staged raw7 @k4, 128-row, limit-512 profile.

strict.py defines the grammar across engine variants. This validator operates
after strict.read_trace and never accepts a synthetic zero-commit fixture.
"""
from strict import require


def validate(record):
    b = record["begin"]
    end = record["end"]
    count = end["count"]
    mark = record.get("cancel")
    require(b["cache"] in ("off","live") and b["source"] in ("miss","live","snapshot") and
            b["reused"] % 4 == 0, "outside raw7 off/live-cache profile")
    require(count > 1 or end["offered"] == end["taken"] == 0, "draft work before first round")
    if mark is None:
        return
    phase, at = mark["phase"], mark["at"]
    n, reuse = b["prompt"], b["reused"]
    require(phase in ("groups","reader","recompute") and count == 0 and
            end["reason"] == "cancelled" and reuse <= at < n, "invalid prefill terminal")
    # Serve::reuse rounds hits down to four, as do the only region
    # boundaries (64, 2048). A final partial group cannot stop at n.
    if n-reuse < 512:
        require(phase == "groups" and at % 4 == 0, "not a grouped prefill boundary")
    elif phase == "reader":
        require(at > reuse and at % 128 == 0, "not a paired reader boundary")
    else:
        require(phase == "recompute" and n > 2048 and at == n-1 and record["reader"],
                "not the far recompute boundary")
