#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic positive and negative tests for audit_s5_captures.py.

Writes temporary fixtures exclusively under s5oracle/tmp. Never prints raw token content.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import struct
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

os.environ["VJ_ALLOW_GPU"] = "0"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import audit_s5_captures as aud  # noqa: E402

TMP_ROOT = HERE / "tmp" / "synthetic_tests"


def write_cap(
    path: Path,
    *,
    n: int,
    stop: int,
    tail_len: int,
    first: int,
    strength: float,
    pos: np.ndarray,
    anchor: np.ndarray,
    draft_tokens: np.ndarray,
    draft_margins: np.ndarray,
    draft_hidden: np.ndarray,
    gated: np.ndarray,
    chosen: np.ndarray,
    top_ids: np.ndarray,
    top_logits: np.ndarray,
    magic: bytes = aud.MAGIC,
    depth: int = aud.EXPECTED_DEPTH,
    dim: int = aud.EXPECTED_DIM,
    top: int = aud.EXPECTED_TOP,
    strength_bits_override: int | None = None,
) -> None:
    s_bits = aud.float32_bits(strength) if strength_bits_override is None else strength_bits_override
    hdr = struct.pack("<8I", n, depth, dim, top, stop, tail_len, first, s_bits)
    row_dtype = aud.build_row_dtype(depth, dim, top)
    buf = np.zeros(n, dtype=row_dtype)
    buf["pos"] = pos
    buf["anchor"] = anchor
    buf["drafts"]["token"] = draft_tokens
    buf["drafts"]["margin"] = draft_margins
    buf["drafts"]["hidden"] = draft_hidden
    buf["gated"] = gated
    buf["chosen"] = chosen
    buf["top"]["id"] = top_ids
    buf["top"]["logit"] = top_logits
    with path.open("wb") as f:
        f.write(magic)
        f.write(hdr)
        f.write(buf.tobytes())


def make_top64(chosen: np.ndarray, sentinel_offset: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Create valid strictly ordered top-64 arrays with one intentional tie pair."""
    n = chosen.shape[0]
    ids = np.zeros((n, aud.EXPECTED_TOP), dtype="<u4")
    logits = np.zeros((n, aud.EXPECTED_TOP), dtype="<f4")
    for t in range(n):
        c = int(chosen[t])
        row_ids = [c]
        cand = sentinel_offset + t * 100
        while len(row_ids) < aud.EXPECTED_TOP:
            if cand != c and cand not in row_ids:
                row_ids.append(cand)
            cand += 1
        row_logits = [20.0 - 0.1 * i for i in range(aud.EXPECTED_TOP)]
        # Create an exact tie at indices (2, 3) with ascending token id tie-break.
        if row_ids[2] > row_ids[3]:
            row_ids[2], row_ids[3] = row_ids[3], row_ids[2]
        row_logits[3] = row_logits[2]
        ids[t] = row_ids
        logits[t] = row_logits
    return ids, logits


def make_fixture(
    case_dir: Path,
    *,
    n: int = 12,
    stop: int = 8192,
    tail_len: int = 16,
    scale: float = 0.0,
    split: str = "train",
    name: str = "code",
    anchor: np.ndarray | None = None,
    chosen: np.ndarray | None = None,
    draft_tokens: np.ndarray | None = None,
    write_cap_file: bool = True,
) -> dict:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    rid = f"{stop}-{name}"
    arm = "think" if scale > 0 else "base"
    cap_name = f"{rid}.{arm}.cap"

    if anchor is None:
        # Contains thought open 34 at t=2, close 35 at t=7, open 34 at t=9
        anchor = np.array([173291, 173292, 34, 173293, 173294, 173295, 173296, 35, 173297, 34, 173298, 173299][:n], dtype="<u4")
    if chosen is None:
        # Match anchor[t+1] except at last row
        chosen = np.empty(n, dtype="<u4")
        if n > 1:
            chosen[:-1] = anchor[1:]
        chosen[-1] = 219847
    if draft_tokens is None:
        draft_tokens = np.full((n, aud.EXPECTED_DEPTH), 155321, dtype="<u4")
        # Row 0: perfect 3-token acceptance
        if n >= 4:
            draft_tokens[0] = [chosen[0], chosen[1], chosen[2]]
        # Row 1: depth 1 & 2 match, depth 3 misses
        if n >= 4:
            draft_tokens[1] = [chosen[1], chosen[2], 155322]
        # Row 2: depth 1 matches, depth 2 misses
        if n >= 4:
            draft_tokens[2] = [chosen[2], 155323, 155324]

    anchor_path = case_dir / f"{rid}.anchor.ids"
    tail_path = case_dir / f"{name}.1.ids"
    anchor.astype("<u4").tofile(anchor_path)
    np.full(tail_len, 1001, dtype="<u4").tofile(tail_path)
    sha = hashlib.sha256(anchor_path.read_bytes()).hexdigest()

    entry = {
        "id": rid,
        "split": split,
        "rows": n,
        "tail": tail_len,
        "stop": stop,
        "scale": scale,
        "capture": cap_name,
        "source": f"/fake/{rid}.pt",
        "source_sha256": "0" * 64,
        "anchors_sha256": sha,
    }
    manifest = case_dir / "paired.jsonl"
    manifest.write_text(json.dumps(entry) + "\n", encoding="utf-8")

    pos = (stop + tail_len + np.arange(n, dtype=np.uint64)).astype("<u4")
    margins = np.full((n, aud.EXPECTED_DEPTH), 0.25, dtype="<f4")
    hidden = np.full((n, aud.EXPECTED_DEPTH, aud.EXPECTED_DIM), 0.01, dtype="<f4")
    gated = aud.expected_thought_gate(anchor, scale)
    top_ids, top_logits = make_top64(chosen, sentinel_offset=2000)

    data = dict(
        n=n,
        stop=stop,
        tail_len=tail_len,
        first=int(anchor[0]),
        strength=scale,
        pos=pos,
        anchor=anchor,
        draft_tokens=draft_tokens,
        draft_margins=margins,
        draft_hidden=hidden,
        gated=gated,
        chosen=chosen,
        top_ids=top_ids,
        top_logits=top_logits,
        entry=entry,
        cap_path=case_dir / cap_name,
        anchor_path=anchor_path,
        manifest=manifest,
    )
    if write_cap_file:
        write_cap(
            data["cap_path"],
            n=n,
            stop=stop,
            tail_len=tail_len,
            first=data["first"],
            strength=scale,
            pos=pos,
            anchor=anchor,
            draft_tokens=draft_tokens,
            draft_margins=margins,
            draft_hidden=hidden,
            gated=gated,
            chosen=chosen,
            top_ids=top_ids,
            top_logits=top_logits,
        )
    return data


class AuditTests(unittest.TestCase):
    def setUp(self) -> None:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)

    def case_dir(self, name: str) -> Path:
        return TMP_ROOT / name

    def test_valid_pair_and_no_token_leak(self) -> None:
        d = self.case_dir("valid_pair")
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

        anchor = np.array([173291, 173292, 34, 173293, 173294, 35, 173295, 34, 173296, 173297], dtype="<u4")
        n = anchor.size
        base_chosen = np.empty(n, dtype="<u4")
        base_chosen[:-1] = anchor[1:]
        base_chosen[-1] = 219847

        # Think diverges inside gate (t=2..4 and t=7..9)
        think_chosen = base_chosen.copy()
        think_chosen[3] = 219901
        think_chosen[4] = 219902
        think_chosen[8] = 219903

        base_d = np.full((n, 3), 155321, dtype="<u4")
        base_d[0] = [base_chosen[0], base_chosen[1], base_chosen[2]]
        base_d[1] = [base_chosen[1], base_chosen[2], 155322]
        think_d = base_d.copy()
        think_d[3, 0] = think_chosen[3]

        entries = []
        for scale, ch, dr, sp in [(0, base_chosen, base_d, "train"), (0.85, think_chosen, think_d, "train")]:
            rid = "8192-code"
            arm = "think" if scale > 0 else "base"
            cap_name = f"{rid}.{arm}.cap"
            ap = d / f"{rid}.anchor.ids"
            tp = d / "code.1.ids"
            anchor.tofile(ap)
            np.full(16, 1001, dtype="<u4").tofile(tp)
            sha = hashlib.sha256(ap.read_bytes()).hexdigest()
            entries.append(
                {
                    "id": rid,
                    "split": sp,
                    "rows": n,
                    "tail": 16,
                    "stop": 8192,
                    "scale": scale,
                    "capture": cap_name,
                    "source": "/fake/s.pt",
                    "source_sha256": "0" * 64,
                    "anchors_sha256": sha,
                }
            )
            top_ids, top_logits = make_top64(ch, sentinel_offset=3000)
            write_cap(
                d / cap_name,
                n=n,
                stop=8192,
                tail_len=16,
                first=int(anchor[0]),
                strength=float(scale),
                pos=(8192 + 16 + np.arange(n, dtype=np.uint64)).astype("<u4"),
                anchor=anchor,
                draft_tokens=dr,
                draft_margins=np.full((n, 3), 0.5, dtype="<f4"),
                draft_hidden=np.full((n, 3, aud.EXPECTED_DIM), 0.1, dtype="<f4"),
                gated=aud.expected_thought_gate(anchor, float(scale)),
                chosen=ch,
                top_ids=top_ids,
                top_logits=top_logits,
            )
        (d / "paired.jsonl").write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

        buf = io.StringIO()
        json_out = d / "report.json"
        with redirect_stdout(buf):
            rc = aud.main(["--track-dir", str(d), "--json-out", str(json_out), "--require-complete"])
        self.assertEqual(rc, 0)
        text = buf.getvalue() + json_out.read_text(encoding="utf-8")
        # Ensure sentinel token IDs never appear in logs or JSON output.
        for sentinel in ("173291", "173292", "219847", "219901", "155321"):
            self.assertNotIn(sentinel, text)

        rep = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertTrue(rep["ok"])
        self.assertTrue(rep["complete"])
        self.assertEqual(rep["pair_summary"]["train"]["top1_agree_pre_gate_rate"], 1.0)
        self.assertLess(rep["pair_summary"]["train"]["top1_agree_gated_on_rate"], 1.0)
        self.assertEqual(rep["pair_summary"]["train"]["gated_on_rows"], 6)

    def test_missing_capture_incomplete_exit_codes(self) -> None:
        d = self.case_dir("missing_cap")
        make_fixture(d, write_cap_file=False)
        rep = aud.audit_track5(d)
        self.assertTrue(rep["ok"])
        self.assertFalse(rep["complete"])
        self.assertEqual(rep["counts"]["missing"], 1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(aud.main(["--track-dir", str(d)]), 0)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(aud.main(["--track-dir", str(d), "--require-complete"]), 1)

    def test_bad_magic_and_truncation(self) -> None:
        d = self.case_dir("bad_magic")
        fx = make_fixture(d)
        write_cap(
            fx["cap_path"],
            n=fx["n"],
            stop=fx["stop"],
            tail_len=fx["tail_len"],
            first=fx["first"],
            strength=fx["strength"],
            pos=fx["pos"],
            anchor=fx["anchor"],
            draft_tokens=fx["draft_tokens"],
            draft_margins=fx["draft_margins"],
            draft_hidden=fx["draft_hidden"],
            gated=fx["gated"],
            chosen=fx["chosen"],
            top_ids=fx["top_ids"],
            top_logits=fx["top_logits"],
            magic=b"BADMAGIC",
        )
        rep = aud.audit_track5(d)
        self.assertFalse(rep["ok"])
        self.assertIn("cap_bad_magic", rep["captures"][0]["errors"])

        # Truncate a valid file
        d2 = self.case_dir("truncated")
        fx2 = make_fixture(d2)
        raw = fx2["cap_path"].read_bytes()
        fx2["cap_path"].write_bytes(raw[:-16])
        rep2 = aud.audit_track5(d2)
        self.assertFalse(rep2["ok"])
        self.assertEqual(rep2["captures"][0]["status"], "incomplete_or_truncated")
        self.assertTrue(any(e.startswith("cap_size_mismatch") for e in rep2["captures"][0]["errors"]))

        # Trailing garbage bytes
        fx2["cap_path"].write_bytes(raw + b"\x00\x00\x00\x00")
        rep3 = aud.audit_track5(d2)
        self.assertFalse(rep3["ok"])
        self.assertEqual(rep3["captures"][0]["status"], "fail")
        self.assertTrue(any(e.startswith("cap_size_mismatch") for e in rep3["captures"][0]["errors"]))

    def test_vocab_and_nonfinite_errors(self) -> None:
        d = self.case_dir("vocab_nonfinite")
        fx = make_fixture(d)
        dt = fx["draft_tokens"].copy()
        dt[1, 0] = aud.VOCAB_SIZE
        dm = fx["draft_margins"].copy()
        dm[0, 1] = -0.1
        dh = fx["draft_hidden"].copy()
        dh[0, 2, 5] = np.nan
        tl = fx["top_logits"].copy()
        tl[2, 5] = np.inf
        write_cap(
            fx["cap_path"],
            n=fx["n"],
            stop=fx["stop"],
            tail_len=fx["tail_len"],
            first=aud.VOCAB_SIZE + 1,
            strength=fx["strength"],
            pos=fx["pos"],
            anchor=fx["anchor"],
            draft_tokens=dt,
            draft_margins=dm,
            draft_hidden=dh,
            gated=fx["gated"],
            chosen=fx["chosen"],
            top_ids=fx["top_ids"],
            top_logits=tl,
        )
        rep = aud.audit_track5(d)
        errs = rep["captures"][0]["errors"]
        self.assertIn("header_first_oob_vocab", errs)
        self.assertTrue(any(e.startswith("draft_token_oob_vocab") for e in errs))
        self.assertTrue(any(e.startswith("draft_margin_negative") for e in errs))
        self.assertTrue(any(e.startswith("draft_hidden_nonfinite") for e in errs))
        self.assertTrue(any(e.startswith("top64_nonfinite_logits") for e in errs))

    def test_anchor_pos_and_eos_violations(self) -> None:
        d = self.case_dir("anchor_pos_eos")
        fx = make_fixture(d)
        bad_pos = fx["pos"].copy()
        bad_pos[4] += 1
        bad_anchor = fx["anchor"].copy()
        bad_anchor[3] = 2  # EOS inside anchor
        write_cap(
            fx["cap_path"],
            n=fx["n"],
            stop=fx["stop"],
            tail_len=fx["tail_len"],
            first=fx["first"],
            strength=fx["strength"],
            pos=bad_pos,
            anchor=bad_anchor,
            draft_tokens=fx["draft_tokens"],
            draft_margins=fx["draft_margins"],
            draft_hidden=fx["draft_hidden"],
            gated=fx["gated"],
            chosen=fx["chosen"],
            top_ids=fx["top_ids"],
            top_logits=fx["top_logits"],
        )
        rep = aud.audit_track5(d)
        errs = rep["captures"][0]["errors"]
        self.assertTrue(any(e.startswith("pos_misalignment") for e in errs))
        self.assertTrue(any(e.startswith("anchor_token_mismatch") for e in errs))
        self.assertTrue(any(e.startswith("cap_eos_in_anchor") for e in errs))

        # Also test anchor.ids itself containing EOS
        d2 = self.case_dir("anchor_file_eos")
        a2 = np.array([100, 101, 2, 103, 104], dtype="<u4")
        make_fixture(d2, n=5, anchor=a2)
        rep2 = aud.audit_track5(d2)
        self.assertFalse(rep2["ok"])
        self.assertTrue(any(e.startswith("eos_in_anchor") for e in rep2["captures"][0]["errors"]))

    def test_thought_gate_34_35_2_rules(self) -> None:
        # Pure unit check of 34 / 35 / 2 transitions
        seq = np.array([10, 34, 11, 12, 35, 13, 34, 14, 2, 15, 34, 16], dtype="<u4")
        self.assertTrue(
            np.array_equal(
                aud.expected_thought_gate(seq, 0.85),
                np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=np.uint32),
            )
        )
        self.assertTrue(np.array_equal(aud.expected_thought_gate(seq, 0.0), np.zeros(seq.size, dtype=np.uint32)))

        # Capture with broken gate (stays on after 35)
        d = self.case_dir("bad_gate")
        fx = make_fixture(d, scale=0.85)
        bad_gate = fx["gated"].copy()
        bad_gate[7] = 1  # token 35 is at index 7, must be 0
        write_cap(
            fx["cap_path"],
            n=fx["n"],
            stop=fx["stop"],
            tail_len=fx["tail_len"],
            first=fx["first"],
            strength=0.85,
            pos=fx["pos"],
            anchor=fx["anchor"],
            draft_tokens=fx["draft_tokens"],
            draft_margins=fx["draft_margins"],
            draft_hidden=fx["draft_hidden"],
            gated=bad_gate,
            chosen=fx["chosen"],
            top_ids=fx["top_ids"],
            top_logits=fx["top_logits"],
        )
        rep = aud.audit_track5(d)
        self.assertFalse(rep["ok"])
        self.assertTrue(any(e.startswith("thought_gate_mismatch") for e in rep["captures"][0]["errors"]))

        # Base capture with non-zero gate
        d2 = self.case_dir("bad_base_gate")
        fx2 = make_fixture(d2, scale=0.0)
        bg = fx2["gated"].copy()
        bg[2] = 1
        write_cap(
            fx2["cap_path"],
            n=fx2["n"],
            stop=fx2["stop"],
            tail_len=fx2["tail_len"],
            first=fx2["first"],
            strength=0.0,
            pos=fx2["pos"],
            anchor=fx2["anchor"],
            draft_tokens=fx2["draft_tokens"],
            draft_margins=fx2["draft_margins"],
            draft_hidden=fx2["draft_hidden"],
            gated=bg,
            chosen=fx2["chosen"],
            top_ids=fx2["top_ids"],
            top_logits=fx2["top_logits"],
        )
        rep2 = aud.audit_track5(d2)
        self.assertIn("base_gate_unexpectedly_active:count=1", rep2["captures"][0]["errors"])

    def test_top64_order_tiebreak_duplicate_argmax(self) -> None:
        d = self.case_dir("bad_top64")
        fx = make_fixture(d)
        ti = fx["top_ids"].copy()
        tl = fx["top_logits"].copy()
        # Row 0: argmax != chosen
        ti[0, 0] = 99999
        # Row 1: order violation
        tl[1, 5], tl[1, 6] = tl[1, 6], tl[1, 5]
        # Row 2: tie-break violation (same logit, higher id before lower id)
        ti[2, 2], ti[2, 3] = ti[2, 3], ti[2, 2]
        # Row 3: non-adjacent duplicate id
        ti[3, 10] = ti[3, 1]
        write_cap(
            fx["cap_path"],
            n=fx["n"],
            stop=fx["stop"],
            tail_len=fx["tail_len"],
            first=fx["first"],
            strength=fx["strength"],
            pos=fx["pos"],
            anchor=fx["anchor"],
            draft_tokens=fx["draft_tokens"],
            draft_margins=fx["draft_margins"],
            draft_hidden=fx["draft_hidden"],
            gated=fx["gated"],
            chosen=fx["chosen"],
            top_ids=ti,
            top_logits=tl,
        )
        rep = aud.audit_track5(d)
        errs = rep["captures"][0]["errors"]
        self.assertTrue(any(e.startswith("top64_argmax_mismatch_chosen") for e in errs))
        self.assertTrue(any(e.startswith("top64_order_violation") for e in errs))
        self.assertTrue(any(e.startswith("top64_tie_break_violation") for e in errs))
        self.assertTrue(any(e.startswith("top64_duplicate_ids") for e in errs))

    def test_depth_eligibility_and_bad_depth_masks(self) -> None:
        # Build sequence testing:
        # - Row 0: draft[0,0]==chosen[0]==anchor[1] AND draft[0,1]==chosen[1]==anchor[2] -> d1,d2,d3 eligible
        # - Row 1: chosen[1] diverges from anchor[2]; draft[1,0]==chosen[1] != anchor[2] -> d2 INELIGIBLE
        # - Row 2: chosen[2] diverges from anchor[3]; draft[2,0]==anchor[3] != chosen[2] -> d2 INELIGIBLE
        # - Row 3: chosen[3]==2 (EOS) -> d1 eligible at row 3, d2/d3 at row 3 INELIGIBLE, rows 4+ INELIGIBLE
        anchor = np.array([500, 501, 502, 503, 504, 505, 506], dtype="<u4")
        chosen = np.array([501, 777, 888, 2, 505, 506, 507], dtype="<u4")
        draft = np.full((7, 3), 999, dtype="<u4")
        draft[0] = [501, 777, 888]  # d2: prev=501==anchor[1]==chosen[0] OK; d3: prev=777!=anchor[2](502) -> d3 FALSE!
        draft[1] = [777, 888, 999]  # prev=chosen[1] but != anchor[2] -> d2 FALSE!
        draft[2] = [503, 999, 999]  # prev=anchor[3] but != chosen[2] -> d2 FALSE!
        draft[3] = [504, 505, 506]  # chosen[3]==2 (EOS) -> d2/d3 FALSE!
        draft[4] = [505, 506, 507]  # post-EOS -> d1/d2/d3 FALSE!

        info = aud.compute_depth_eligibility(anchor, chosen, draft)
        exp = info["elig"]
        expected = np.array(
            [
                [True, True, False],
                [True, False, False],
                [True, False, False],
                [True, False, False],
                [False, False, False],
                [False, False, False],
                [False, False, False],
            ],
            dtype=bool,
        )
        self.assertTrue(np.array_equal(exp, expected))
        self.assertEqual(aud.verify_depth_mask(exp, anchor, chosen, draft), [])

        # Now inject every kind of bad depth mask error and verify detection.
        bad = exp.copy()
        bad[0, 2] = True  # d3 anchor mismatch (777 != 502)
        bad[1, 1] = True  # d2 anchor mismatch (777 != 502)
        bad[2, 1] = True  # d2 teacher mismatch (503 != 888)
        bad[3, 1] = True  # d2 after chosen==EOS
        bad[4, 0] = True  # d1 post-EOS
        bad[6, 1] = True  # d2 out of bounds
        bad[5, 2] = True  # d3 non-monotone / OOB
        errs = aud.verify_depth_mask(bad, anchor, chosen, draft)
        self.assertTrue(any("depth_mask_prev_draft_anchor_mismatch_d2" in e for e in errs))
        self.assertTrue(any("depth_mask_prev_draft_teacher_mismatch_d2" in e for e in errs))
        self.assertTrue(any("depth_mask_prev_draft_anchor_mismatch_d3" in e for e in errs))
        self.assertTrue(any("depth_mask_post_eos_d1" in e for e in errs))
        self.assertTrue(any("depth_mask_post_eos_d2" in e for e in errs))
        self.assertTrue(any("depth_mask_oob_d2" in e for e in errs))
        self.assertTrue(any("depth_mask_oob_d3" in e for e in errs))

        # Verify CLI --depth-mask-dir also rejects a bad mask .npy file
        d = self.case_dir("cli_bad_mask")
        make_fixture(d, n=7, anchor=anchor, chosen=chosen, draft_tokens=draft)
        mask_dir = d / "masks"
        mask_dir.mkdir()
        np.save(mask_dir / "8192-code.base.cap.depth_mask.npy", bad)
        rep = aud.audit_track5(d, depth_mask_dir=mask_dir)
        self.assertFalse(rep["ok"])
        self.assertFalse(rep["captures"][0]["external_depth_mask"]["ok"])
        self.assertTrue(any(e.startswith("depth_mask_false_positive") for e in rep["captures"][0]["errors"]))

        # Verify CLI --depth-mask-dir accepts the exact expected mask
        np.save(mask_dir / "8192-code.base.cap.depth_mask.npy", exp)
        rep_ok = aud.audit_track5(d, depth_mask_dir=mask_dir)
        self.assertTrue(rep_ok["ok"])
        self.assertTrue(rep_ok["captures"][0]["external_depth_mask"]["ok"])

    def test_unexpected_cap_and_arena_overflow(self) -> None:
        d = self.case_dir("unexpected_cap")
        make_fixture(d)
        (d / "stray.cap").write_bytes(b"")
        rep = aud.audit_track5(d)
        self.assertFalse(rep["ok"])
        self.assertEqual(rep["unexpected_cap_files"], ["stray.cap"])

        d2 = self.case_dir("arena_overflow")
        make_fixture(d2, stop=1048500, tail_len=80, n=12)
        rep2 = aud.audit_track5(d2)
        self.assertFalse(rep2["ok"])
        self.assertTrue(any("manifest_arena_overflow" in e for e in rep2["manifest_errors"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
