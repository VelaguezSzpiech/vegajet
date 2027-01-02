#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only unit and integration tests for nano_spec_export.py.

Runs cleanly under BOTH:
- /usr/bin/python3 (pure stdlib + numpy, verifies zero torch import)
- /srv/dev/opt/venvs/rocm-kl-lora/bin/python (also tests TorchSpec OfflineDataset pt round-trip)

All temporary artifacts are created strictly under ./tmp.
No private text or tokens are read or printed.
"""

from __future__ import annotations

import os

os.environ["VJ_ALLOW_GPU"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import base64
import io
import json
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nano_spec_export as nse  # noqa: E402

TMP_ROOT = HERE / "tmp"
TMP_ROOT.mkdir(parents=True, exist_ok=True)


def _reference_lengths(path: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Exact copy of P/tools/m5n/fast_drafts.py:lengths for parity verification."""
    a = np.asarray(path)
    y = np.asarray(truth)
    return np.cumprod(
        a == np.stack([np.pad(y[1 + i :], (0, i), constant_values=-2) for i in range(a.shape[1])], axis=1),
        axis=1,
    ).sum(axis=1)


def _write_synthetic_tekken(path: Path) -> dict[str, int]:
    """Create a tiny synthetic tekken.json with English, foreign, and CJK tokens."""
    nspec = 1000
    pieces = [
        "the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ", "dog ",
        "write ", "python ", "code ", "function ", "return ", "value ", "and ", "with ",
        "for ", "this ", "file ", "is ", "in ", "a ", "to ", "of ",
        "implement ", "cache ", "memory ", "kernel ", "test ", "edge ", "case ", "data ",
        # Foreign / non-Latin tokens
        "el ", "la ", "los ", "de ", "que ", "con ", "para ", "una ", "por ",
        "der ", "die ", "das ", "und ", "ist ", "nicht ", "ein ", "eine ", "mit ",
        "привет ", "мир ", "тест ",
        "日本語 ", "テスト ",
        "αβγδεζηθικλμνξοπρστυφχψω",
        "α",
    ]
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(p.encode("utf-8")).decode("ascii")}
        for i, p in enumerate(pieces)
    ]
    special_tokens = [
        {"rank": 0, "token_str": "<s>"},
        {"rank": 1, "token_str": "</s>"},
        {"rank": 2, "token_str": "[INST]"},
        {"rank": 3, "token_str": "[/INST]"},
        {"rank": 4, "token_str": "[THINK]"},
        {"rank": 5, "token_str": "[/THINK]"},
    ]
    data = {
        "config": {"default_num_special_tokens": nspec},
        "special_tokens": special_tokens,
        "vocab": vocab,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return {p.strip(): nspec + i for i, p in enumerate(pieces)}


def _write_synthetic_pair(
    directory: Path,
    stem: str,
    stop: int,
    q_tokens: list[int],
    cont_tokens: list[int],
    last_verified: int,
    *,
    dim: int = 16,
    n_taps: int = 6,
    draft_width: int = 7,
    draft_override: np.ndarray | None = None,
    seed: int = 7,
    bad_pos_shift: int = 0,
    bad_anchor_flip: bool = False,
    bad_chain_flip: bool = False,
    bad_nan_tap: bool = False,
    bad_zero_tap: bool = False,
    bad_trailing_byte: bool = False,
    bad_margin: bool = False,
    bad_ms: bool = False,
    bad_token_oob: bool = False,
) -> tuple[Path, Path, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q_len = len(q_tokens)
    cont_len = len(cont_tokens)
    tokens = np.asarray(q_tokens + cont_tokens, dtype="<i4")
    if bad_token_oob:
        tokens[0] = nse.NANO_VOCAB + 5
    n_tok = len(tokens)
    taps = rng.normal(loc=0.5, scale=0.2, size=(n_taps, n_tok, dim)).astype("<f4")
    if bad_nan_tap:
        taps[2, 1, 0] = np.nan
    if bad_zero_tap:
        taps[5, 0, :] = 0.0

    taps_path = directory / f"{stem}.taps"
    with taps_path.open("wb") as f:
        pos = 0
        while pos < n_tok:
            chunk = min(16, n_tok - pos)
            f.write(struct.pack("<I", chunk))
            f.write(tokens[pos : pos + chunk].tobytes())
            f.write(taps[:, pos : pos + chunk, :].tobytes())
            pos += chunk
        if bad_trailing_byte:
            f.write(b"\x00")

    full_cont = np.asarray(cont_tokens + [last_verified], dtype=np.int64)
    if draft_override is not None:
        drafts = draft_override.astype(np.int64)
    else:
        drafts = np.zeros((cont_len, draft_width), dtype=np.int64)
        for t in range(cont_len):
            for k in range(draft_width):
                tgt_i = t + 1 + k
                # Mix exact hits and controlled misses (including post-miss hits to test cumprod vs match!)
                if tgt_i < len(full_cont) and ((t + k) % 3 != 1):
                    drafts[t, k] = full_cont[tgt_i]
                else:
                    drafts[t, k] = 1000 + ((t * 7 + k) % 10)

    mtp_path = directory / f"{stem}.mtp"
    with mtp_path.open("w", encoding="utf-8") as f:
        for t in range(cont_len):
            p = stop + q_len + t + bad_pos_shift
            anchor = int(cont_tokens[t])
            if bad_anchor_flip and t == 0:
                anchor = anchor + 1
            vn = int(full_cont[t + 1])
            if bad_chain_flip and t == 1:
                vn = vn + 1
            parts = [str(p), str(anchor)]
            for k in range(draft_width):
                margin = -0.1 if (bad_margin and t == 0 and k == 0) else 0.25 + 0.05 * k
                ms = 0.0 if (bad_ms and t == 0 and k == 0) else 1.5 + 0.1 * k
                parts.extend([str(int(drafts[t, k])), f"{margin:.6f}", f"{ms:.6f}"])
            parts.append(str(vn))
            f.write(" ".join(parts) + "\n")

    return taps_path, mtp_path, tokens, taps, drafts


class NanoSpecExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory(dir=str(TMP_ROOT), prefix="unit-")
        self.dir = Path(self.td.name)
        self.tok_path = self.dir / "tekken.json"
        self.vocab = _write_synthetic_tekken(self.tok_path)
        self.decoder = nse.TekkenDecoder(self.tok_path)
        # Distinct English question prefixes (>= 20 tokens each)
        self.q_code = [
            self.vocab[w]
            for w in [
                "write", "python", "code", "for", "a", "cache", "function", "with",
                "edge", "case", "test", "and", "return", "the", "value", "in",
                "this", "file", "is", "data",
            ]
        ]
        self.q_prose = [
            self.vocab[w]
            for w in [
                "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
                "in", "this", "file", "for", "the", "memory", "kernel", "and",
                "data", "test", "is", "to",
            ]
        ]
        self.q_edit = [
            self.vocab[w]
            for w in [
                "implement", "memory", "kernel", "test", "in", "this", "python", "file",
                "with", "edge", "case", "value", "and", "return", "the", "data",
                "for", "cache", "code", "function",
            ]
        ]
        self.cont_en = [
            self.vocab[w]
            for w in ["the", "code", "is", "in", "this", "file", "and", "test", "return", "value", "for", "data"]
        ]
        self.last_en = self.vocab["data"]

    def tearDown(self) -> None:
        self.td.cleanup()

    def test_valid_pair_alignment_and_labels_match_fast_drafts(self) -> None:
        tp, mp, tokens, taps, drafts = _write_synthetic_pair(
            self.dir, "8192-code", 8192, self.q_code, self.cont_en, self.last_en
        )
        rec, om = nse.process_pair(
            tp,
            decoder=self.decoder,
            dim=16,
            cont_rows=len(self.cont_en),
            keep_arrays=True,
        )
        self.assertIsNone(om)
        assert rec is not None
        self.assertTrue(rec["alignment"]["aligned"])
        self.assertFalse(rec["has_last_verified_tap"])
        self.assertFalse(rec["has_target_logits"])
        self.assertEqual(rec["last_verified_token"], self.last_en)
        self.assertEqual(rec["alignment"]["n_tokens"], len(self.q_code) + len(self.cont_en))
        self.assertEqual(rec["alignment"]["seq_len_with_last_verified"], len(self.q_code) + len(self.cont_en) + 1)
        self.assertEqual(rec["packed_loss_mask"], f"{len(self.q_code)},{len(self.cont_en)}")

        # Exact parity with fast_drafts.py:lengths
        truth = np.asarray(self.cont_en + [self.last_en], dtype=np.int64)
        expected_acc = _reference_lengths(drafts, truth)
        np.testing.assert_array_equal(rec["_mtp_full"]["accepted_len_k7"], expected_acc)
        np.testing.assert_array_equal(rec["_mtp_full"]["accepted_len_k3"], np.minimum(expected_acc, 3))
        np.testing.assert_array_equal(rec["_mtp_full"]["draft_tokens"], drafts)
        np.testing.assert_array_equal(rec["_tensors"]["input_ids"], tokens)

        # Hidden states must contain taps 0..4 verbatim; last_hidden_states must be tap 5 verbatim.
        expected_aux = np.transpose(taps[:5], (1, 0, 2)).reshape(len(tokens), 5 * 16)
        np.testing.assert_array_equal(rec["_tensors"]["hidden_states"], expected_aux)
        np.testing.assert_array_equal(rec["_tensors"]["last_hidden_states"], taps[5])

        # Verify mask_mode='mtp_targets' excludes `first` (prefill token).
        rec_mt, om_mt = nse.process_pair(
            tp,
            decoder=self.decoder,
            dim=16,
            cont_rows=len(self.cont_en),
            mask_mode="mtp_targets",
            keep_arrays=True,
        )
        self.assertIsNone(om_mt)
        assert rec_mt is not None
        self.assertEqual(rec_mt["packed_loss_mask"], f"{len(self.q_code) + 1},{len(self.cont_en) - 1}")
        self.assertEqual(rec_mt["supervised_tokens"], len(self.cont_en) - 1)

    def test_omits_unaligned_and_corrupt_pairs(self) -> None:
        cases = {
            "badpos": {"bad_pos_shift": 1},
            "badanchor": {"bad_anchor_flip": True},
            "badchain": {"bad_chain_flip": True},
            "badnan": {"bad_nan_tap": True},
            "badzero": {"bad_zero_tap": True},
            "badtrail": {"bad_trailing_byte": True},
            "badmargin": {"bad_margin": True},
            "badms": {"bad_ms": True},
            "badoob": {"bad_token_oob": True},
        }
        for label, kwargs in cases.items():
            sub = self.dir / label
            sub.mkdir()
            tp, _, _, _, _ = _write_synthetic_pair(
                sub, f"8192-{label}", 8192, self.q_code, self.cont_en, self.last_en, **kwargs
            )
            rec, om = nse.process_pair(
                tp, decoder=self.decoder, dim=16, cont_rows=len(self.cont_en), keep_arrays=False
            )
            self.assertIsNone(rec, msg=f"{label} should have been omitted")
            self.assertIsNotNone(om)
            assert om is not None
            self.assertIn(om["category"], ("unaligned", "unaligned_or_corrupt"), msg=f"{label}: {om}")

        # Missing companion .mtp
        sub_m = self.dir / "missing_mtp"
        sub_m.mkdir()
        tp, mp, _, _, _ = _write_synthetic_pair(
            sub_m, "8192-miss", 8192, self.q_code, self.cont_en, self.last_en
        )
        mp.unlink()
        rec, om = nse.process_pair(tp, decoder=self.decoder, dim=16, cont_rows=len(self.cont_en))
        self.assertIsNone(rec)
        assert om is not None
        self.assertEqual(om["category"], "missing_file")

    def test_omits_non_english_and_allows_minor_math_symbols(self) -> None:
        q_ru = [self.vocab["привет"], self.vocab["мир"], self.vocab["тест"], self.vocab["data"]] * 3
        q_jp = [self.vocab["日本語"], self.vocab["テスト"], self.vocab["code"], self.vocab["data"]] * 3
        q_es = [
            self.vocab[w]
            for w in ["el", "la", "los", "de", "que", "con", "para", "una", "por", "el", "la", "de"]
        ]
        q_de = [
            self.vocab[w]
            for w in ["der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "der", "die", "und"]
        ]
        q_greek_heavy = [self.vocab["αβγδεζηθικλμνξοπρστυφχψω"]] + self.q_code[:4]

        for idx, (label, q_toks, c_toks) in enumerate(
            [
                ("ru", q_ru, self.cont_en),
                ("jp", q_jp, self.cont_en),
                ("es", q_es, self.cont_en),
                ("de", q_de, self.cont_en),
                ("greekheavy", q_greek_heavy, self.cont_en),
                ("contru", self.q_code, q_ru),
            ]
        ):
            sub = self.dir / f"lang-{label}"
            sub.mkdir()
            tp, _, _, _, _ = _write_synthetic_pair(
                sub, f"8192-{label}", 8192, q_toks, c_toks, self.last_en, seed=10 + idx
            )
            rec, om = nse.process_pair(tp, decoder=self.decoder, dim=16, cont_rows=len(c_toks))
            self.assertIsNone(rec, msg=f"{label} should be omitted as non-English")
            assert om is not None
            self.assertEqual(om["category"], "non_english", msg=f"{label}: {om}")

        # English proof with 1 Greek symbol (latin_frac > 0.92) must pass.
        q_math_en = self.q_code + [self.vocab["α"]]
        sub_ok = self.dir / "lang-math-ok"
        sub_ok.mkdir()
        tp_ok, _, _, _, _ = _write_synthetic_pair(
            sub_ok, "8192-mathen", 8192, q_math_en, self.cont_en, self.last_en
        )
        rec_ok, om_ok = nse.process_pair(
            tp_ok, decoder=self.decoder, dim=16, cont_rows=len(self.cont_en)
        )
        self.assertIsNone(om_ok)
        assert rec_ok is not None
        self.assertTrue(rec_ok["language_check"]["passed"])

    def test_disjoint_clustering_across_stops_and_suites_and_leakage_flagging(self) -> None:
        in_dir = self.dir / "cluster_in"
        in_dir.mkdir()
        # Same underlying `code` question across 3 stops and 3 wrapper suites (suffix differs)
        for stop in (8192, 249984, 1047552):
            _write_synthetic_pair(in_dir, f"{stop}-code", stop, self.q_code, self.cont_en, self.last_en)
            _write_synthetic_pair(
                in_dir,
                f"{stop}-answer-code",
                stop,
                self.q_code + [self.vocab["data"]],
                self.cont_en,
                self.last_en,
            )
            _write_synthetic_pair(
                in_dir,
                f"{stop}-public-code",
                stop,
                self.q_code + [self.vocab["memory"], self.vocab["kernel"]],
                self.cont_en,
                self.last_en,
            )
        # Distinct `prose` question across 2 stops
        for stop in (8192, 249984):
            _write_synthetic_pair(in_dir, f"{stop}-prose", stop, self.q_prose, self.cont_en, self.last_en)
        # Renamed alias sharing the exact `code` question prefix (tests content-based leakage!)
        _write_synthetic_pair(in_dir, "8192-mystery", 8192, self.q_code, self.cont_en, self.last_en)

        recs = []
        for tp in sorted(in_dir.glob("*.taps")):
            r, om = nse.process_pair(tp, decoder=self.decoder, dim=16, cont_rows=len(self.cont_en))
            self.assertIsNone(om)
            recs.append(r)

        cids = nse.cluster_records(recs, group_by_workload_label=True)
        for r, cid in zip(recs, cids):
            r["workload_id"] = cid
        # Must collapse to exactly 2 clusters: all code (incl. answer/public/stops/mystery) vs prose
        self.assertEqual(len(set(cids)), 2)
        code_cids = {r["workload_id"] for r in recs if r["workload_label"] in ("code", "mystery")}
        prose_cids = {r["workload_id"] for r in recs if r["workload_label"] == "prose"}
        self.assertEqual(len(code_cids), 1)
        self.assertEqual(len(prose_cids), 1)
        self.assertNotEqual(code_cids, prose_cids)

        splits, warns = nse.assign_splits(recs, eval_fraction=0.5, seed=0)
        self.assertEqual(warns, [])
        leak = nse.audit_leakage(recs, splits)
        self.assertFalse(leak["leakage_detected"], msg=str(leak))

        # Force leakage by putting renamed `8192-mystery` in eval while `8192-code` is in train.
        bad_map = {r["data_id"]: "train" for r in recs}
        bad_map["8192-mystery"] = "eval"
        bad_splits, _ = nse.assign_splits(recs, split_map=bad_map)
        bad_leak = nse.audit_leakage(recs, bad_splits)
        self.assertTrue(bad_leak["leakage_detected"])
        self.assertGreater(bad_leak["counts"]["question_prefix_overlaps"], 0)
        self.assertGreater(bad_leak["counts"]["exact_question_overlaps"], 0)
        self.assertGreater(bad_leak["counts"]["cluster_overlaps"], 0)

    def test_single_cluster_does_not_fabricate_eval_split(self) -> None:
        in_dir = self.dir / "single_in"
        in_dir.mkdir()
        _write_synthetic_pair(in_dir, "8192-code", 8192, self.q_code, self.cont_en, self.last_en)
        _write_synthetic_pair(in_dir, "249984-code", 249984, self.q_code, self.cont_en, self.last_en)
        recs = [
            nse.process_pair(tp, decoder=self.decoder, dim=16, cont_rows=len(self.cont_en))[0]
            for tp in sorted(in_dir.glob("*.taps"))
        ]
        for r, cid in zip(recs, nse.cluster_records(recs)):
            r["workload_id"] = cid
        splits, warns = nse.assign_splits(recs, eval_fraction=0.5, seed=0)
        self.assertEqual(splits, ["train", "train"])
        self.assertIn("single_cluster_no_eval", warns)

    def test_cli_destination_safety_and_npz_backend_no_torch(self) -> None:
        in_dir = self.dir / "cli_in"
        in_dir.mkdir()
        _write_synthetic_pair(in_dir, "8192-code", 8192, self.q_code, self.cont_en, self.last_en)
        _write_synthetic_pair(in_dir, "8192-prose", 8192, self.q_prose, self.cont_en, self.last_en)

        # Missing --out without --dry-run must error out.
        with self.assertRaises(SystemExit):
            with redirect_stderr(io.StringIO()):
                nse.run_cli(["--input", str(in_dir), "--tokenizer", str(self.tok_path)])

        # Protected path refusal.
        with self.assertRaises(ValueError):
            nse.check_destination_safe(Path("/srv/dev/projects/m5n-fast/bad"), overwrite=True)
        with self.assertRaises(ValueError):
            nse.check_destination_safe(Path("/srv/dev-bulk/builds/m5n/fast/bench/bad"), overwrite=True)

        # Pure-numpy npz write into explicit tmp destination.
        out_npz = self.dir / "out_npz"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = nse.run_cli(
                [
                    "--input", str(in_dir),
                    "--out", str(out_npz),
                    "--backend", "npz",
                    "--dtype", "float32",
                    "--tokenizer", str(self.tok_path),
                    "--dim", "16",
                    "--cont-rows", str(len(self.cont_en)),
                    "--eval-fraction", "0.5",
                    "--fail-on-leakage",
                ]
            )
        self.assertEqual(rc, 0)
        out_text = buf.getvalue()
        self.assertIn("written=2", out_text)
        # Ensure zero decoded words appear in CLI stdout or report JSON.
        rep = json.loads((out_npz / "conversion_report.json").read_text(encoding="utf-8"))
        rep_str = json.dumps(rep)
        for private_word in ("quick", "brown", "jumps", "lazy"):
            self.assertNotIn(private_word, out_text)
            self.assertNotIn(private_word, rep_str)
        self.assertFalse(rep["synthesized_states"])
        self.assertFalse(rep["synthesized_logits"])
        self.assertFalse(rep["summary"]["leakage_detected"])

        # Refuse non-empty destination without --overwrite.
        with self.assertRaises(ValueError):
            nse.run_cli(
                [
                    "--input", str(in_dir),
                    "--out", str(out_npz),
                    "--backend", "npz",
                    "--dtype", "float32",
                    "--tokenizer", str(self.tok_path),
                    "--dim", "16",
                    "--cont-rows", str(len(self.cont_en)),
                ]
            )

        # Load back npz samples and confirm metadata & arrays.
        manifest = [
            json.loads(line)
            for line in (out_npz / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(manifest), 2)
        for row in manifest:
            with np.load(out_npz / row["file"], allow_pickle=False) as z:
                self.assertNotIn("target", z.files)
                meta = json.loads(str(z["metadata_json"]))
                self.assertFalse(meta["has_last_verified_tap"])
                self.assertFalse(meta["has_target_logits"])
                self.assertEqual(z["hidden_states"].shape, (row["seq_len"], 5 * 16))
                self.assertEqual(z["last_hidden_states"].shape, (row["seq_len"], 16))
                self.assertEqual(z["mtp_draft_tokens"].shape, (len(self.cont_en), 7))

        # --fail-on-leakage must return rc=2 and NOT write destination.
        bad_split = self.dir / "bad_split.json"
        # Use second pair with identical q_code prefix to force cross-split leakage
        _write_synthetic_pair(in_dir, "8192-edit", 8192, self.q_code, self.cont_en, self.last_en)
        bad_split.write_text(
            json.dumps({"8192-code": "train", "8192-edit": "eval", "8192-prose": "train"}),
            encoding="utf-8",
        )
        blocked_out = self.dir / "blocked_out"
        with redirect_stdout(io.StringIO()):
            rc_bad = nse.run_cli(
                [
                    "--input", str(in_dir),
                    "--out", str(blocked_out),
                    "--backend", "npz",
                    "--dtype", "float32",
                    "--tokenizer", str(self.tok_path),
                    "--dim", "16",
                    "--cont-rows", str(len(self.cont_en)),
                    "--split-map", str(bad_split),
                    "--fail-on-leakage",
                ]
            )
        self.assertEqual(rc_bad, 2)
        self.assertFalse(blocked_out.exists())

    def test_offline_pt_backend_loads_in_torchspec(self) -> None:
        try:
            import torch
            from torchspec.offline.dataset import OfflineDataset
        except Exception as exc:
            self.skipTest(f"torch/OfflineDataset unavailable in this interpreter: {exc}")

        in_dir = self.dir / "pt_in"
        in_dir.mkdir()
        _write_synthetic_pair(in_dir, "8192-code", 8192, self.q_code, self.cont_en, self.last_en)
        _write_synthetic_pair(in_dir, "8192-prose", 8192, self.q_prose, self.cont_en, self.last_en)
        out_pt = self.dir / "out_pt"
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = nse.run_cli(
                [
                    "--input", str(in_dir),
                    "--out", str(out_pt),
                    "--backend", "offline-pt",
                    "--dtype", "float32",
                    "--tokenizer", str(self.tok_path),
                    "--dim", "16",
                    "--cont-rows", str(len(self.cont_en)),
                    "--eval-fraction", "0.5",
                    "--fail-on-leakage",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertFalse(torch.cuda.is_initialized())
        ds = OfflineDataset(out_pt)
        self.assertEqual(ds.count("train"), 1)
        self.assertEqual(ds.count("eval"), 1)
        self.assertFalse(ds.metadata["last_hidden_states_prenorm"])
        self.assertEqual(ds.metadata["capture"]["aux_hidden_states_layers"], [3, 12, 21, 22, 32])
        for split in ("train", "eval"):
            for row in ds.rows(split):
                rec = ds.load(row)
                seq_len = int(rec["input_ids"].shape[0])
                self.assertEqual(tuple(rec["hidden_states"].shape), (seq_len, 5 * 16))
                self.assertEqual(tuple(rec["last_hidden_states"].shape), (seq_len, 16))
                self.assertNotIn("target", rec)
                self.assertFalse(rec["metadata"]["has_last_verified_tap"])
                self.assertFalse(rec["metadata"]["has_target_logits"])
                self.assertEqual(len(rec["metadata"]["mtp"]["draft_tokens"]), len(self.cont_en))
                m_np = nse.unpack_loss_mask_np(rec["packed_loss_mask"], seq_len)
                self.assertEqual(int(m_np.sum()), len(self.cont_en))
                self.assertEqual(int(m_np[-len(self.cont_en) :].sum()), len(self.cont_en))
                self.assertEqual(int(m_np[: -len(self.cont_en)].sum()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
