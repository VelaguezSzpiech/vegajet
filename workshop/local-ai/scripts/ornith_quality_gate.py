#!/usr/bin/env python3
"""Fail-closed quality and populated-context evidence checks for Ornith autotuning.

This module validates evidence; it launches no engine and invents no scores. PPL
is accepted only from the q36 native full-logit scorer under one frozen corpus,
tokenizer and scoring protocol. Top-1 agreement is never treated as PPL.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

SHA256_LEN = 64
QUALITY_PROTOCOL = "ornith-quality-evidence-v1"
PPL_PROTOCOL = "q36-native-ppl-v1"
EXPECTED_PROMPT_TOKENS = 65536
MIN_REPEATS = 3
MIN_HELDOUT_CODE_CHECKS = 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == SHA256_LEN and all(c in "0123456789abcdef" for c in value)


def _resolve_ref(ref: Any, label: str, base_dir: Path | None) -> tuple[Path, str]:
    if not isinstance(ref, Mapping):
        raise ValueError(f"{label} must be a path/sha256 reference")
    raw_path, expected = ref.get("path"), ref.get("sha256")
    if not isinstance(raw_path, str) or not raw_path or not _is_sha(expected):
        raise ValueError(f"{label} requires path and lowercase SHA-256")
    path = Path(raw_path)
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"{label} artifact does not exist: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {path}")
    return path, actual


def _identity_ok(value: Any, expected: Mapping[str, Any], label: str) -> None:
    if not isinstance(value, Mapping) or dict(value) != dict(expected):
        raise ValueError(f"{label} identity differs from the expected model/engine/image/tokenizer")
    model = value.get("model")
    if not isinstance(model, Mapping) or not isinstance(model.get("id"), str) or not model["id"]:
        raise ValueError(f"{label}.model requires an ID")
    hashes = model.get("sha256")
    if not isinstance(hashes, Mapping) or not hashes or any(not _is_sha(x) for x in hashes.values()):
        raise ValueError(f"{label}.model.sha256 must identify every shard")
    engine = value.get("engine")
    image = value.get("image")
    tokenizer = value.get("tokenizer")
    if not isinstance(engine, Mapping) or not _is_sha(engine.get("sha256")):
        raise ValueError(f"{label}.engine.sha256 is required")
    if not isinstance(image, Mapping) or not isinstance(image.get("digest"), str) or not image["digest"].startswith("sha256:"):
        raise ValueError(f"{label}.image.digest is required")
    if not isinstance(tokenizer, Mapping) or not _is_sha(tokenizer.get("sha256")):
        raise ValueError(f"{label}.tokenizer.sha256 is required")


def _finite_positive(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return result


def _load_json_ref(ref: Any, label: str, base_dir: Path | None) -> dict[str, Any]:
    path, digest = _resolve_ref(ref, label, base_dir)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} JSON must be an object")
    return value


def _measurement(measurement: Any, expected: Mapping[str, Any], label: str,
                 base_dir: Path | None) -> tuple[float, dict[str, Any]]:
    if not isinstance(measurement, Mapping):
        raise ValueError(f"{label} measurement is missing")
    _identity_ok(measurement.get("identity"), expected, label)
    corpus = measurement.get("corpus")
    scorer = measurement.get("scorer")
    if not isinstance(corpus, Mapping) or not isinstance(scorer, Mapping):
        raise ValueError(f"{label} requires corpus and scorer identities")
    if not _is_sha(corpus.get("sha256")) or corpus.get("token_count") != 2048:
        raise ValueError(f"{label} corpus must be the hashed fixed 2048-token corpus")
    if corpus.get("tokenizer_sha256") != expected["tokenizer"]["sha256"]:
        raise ValueError(f"{label} corpus tokenizer identity mismatch")
    if scorer.get("name") != PPL_PROTOCOL or not _is_sha(scorer.get("sha256")):
        raise ValueError(f"{label} must use the versioned native q36 PPL scorer")
    if scorer.get("scored_tokens") != 2047 or scorer.get("vocab_size") != 248320:
        raise ValueError(f"{label} scorer target count/vocabulary mismatch")
    if scorer.get("tokenizer_sha256") != expected["tokenizer"]["sha256"]:
        raise ValueError(f"{label} scorer tokenizer identity mismatch")
    value = _finite_positive(measurement.get("ppl"), f"{label}.ppl")
    if measurement.get("top1_agreement") is not None:
        # It is allowed as a diagnostic, but never read as PPL.
        _finite_positive(measurement["top1_agreement"], f"{label}.top1_agreement")
    manifest = _load_json_ref(measurement.get("manifest_ref"), f"{label}.run_manifest", base_dir)
    score_artifact = _load_json_ref(measurement.get("score_ref"), f"{label}.score_artifact", base_dir)
    if score_artifact.get("protocol") != PPL_PROTOCOL or score_artifact.get("ppl") != measurement.get("ppl"):
        raise ValueError(f"{label} PPL does not match its native score artifact")
    if score_artifact.get("corpus_sha256") != corpus.get("sha256") or score_artifact.get("tokenizer_sha256") != corpus.get("tokenizer_sha256"):
        raise ValueError(f"{label} score artifact corpus identity mismatch")
    if score_artifact.get("protocol_sha256") != scorer.get("sha256"):
        raise ValueError(f"{label} score artifact protocol mismatch")
    if not manifest.get("id"):
        raise ValueError(f"{label} run manifest lacks a run ID")
    return value, {"ppl": value, "manifest_id": manifest["id"]}


def evaluate_quality(
    quality_evidence: Mapping[str, Any] | None,
    expected_identity: Mapping[str, Any],
    base_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate same-protocol native PPL; missing evidence is explicitly ungated."""
    if quality_evidence is None:
        return {"status": "QUALITY_UNGATED", "metric": "ppl", "value": None,
                "reference": None, "diagnostic": "native PPL evidence is absent"}
    if not isinstance(quality_evidence, Mapping):
        return {"status": "INVALID", "metric": "ppl", "value": None,
                "reference": None, "diagnostic": "quality evidence must be an object"}
    if quality_evidence.get("schema") != 1 or quality_evidence.get("protocol") != QUALITY_PROTOCOL:
        return {"status": "INVALID", "metric": "ppl", "value": None,
                "reference": None, "diagnostic": "unsupported quality evidence schema/protocol"}
    if not isinstance(expected_identity, Mapping):
        return {"status": "INVALID", "metric": "ppl", "value": None,
                "reference": None, "diagnostic": "expected identity must be an object"}
    if quality_evidence.get("identity") != dict(expected_identity):
        return {"status": "INVALID", "metric": "ppl", "value": None,
                "reference": None, "diagnostic": "quality evidence identity mismatch"}
    baseline = quality_evidence.get("baseline")
    candidate = quality_evidence.get("candidate")
    if baseline is None or candidate is None:
        return {"status": "QUALITY_UNGATED", "metric": "ppl", "value": None,
                "reference": None, "diagnostic": "baseline or candidate native PPL is missing"}
    try:
        base = Path(base_dir).resolve() if base_dir is not None else None
        baseline_ppl, bmeta = _measurement(baseline, expected_identity, "baseline", base)
        candidate_ppl, cmeta = _measurement(candidate, expected_identity, "candidate", base)
        bc, cc = baseline["corpus"], candidate["corpus"]
        bs, cs = baseline["scorer"], candidate["scorer"]
        for key in ("sha256", "token_count", "tokenizer_sha256"):
            if bc.get(key) != cc.get(key):
                raise ValueError(f"baseline/candidate corpus {key} differs")
        for key in ("name", "sha256", "scored_tokens", "vocab_size", "tokenizer_sha256"):
            if bs.get(key) != cs.get(key):
                raise ValueError(f"baseline/candidate scorer {key} differs")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"status": "INVALID", "metric": "ppl", "value": None,
                "reference": None, "diagnostic": str(exc)}
    status = "PASS" if candidate_ppl <= baseline_ppl * 1.01 else "FAIL"
    return {"status": status, "metric": "ppl", "value": candidate_ppl,
            "reference": baseline_ppl, "max_allowed": baseline_ppl * 1.01,
            "diagnostic": "native q36 PPL within 1% reference" if status == "PASS" else "native q36 PPL exceeds 1% reference",
            "baseline_run_id": bmeta["manifest_id"], "candidate_run_id": cmeta["manifest_id"]}


def _response_text(repeat: Mapping[str, Any], label: str, base_dir: Path | None) -> str:
    value = repeat.get("response_text")
    if isinstance(value, str):
        return value
    ref = repeat.get("response_ref")
    if ref is None:
        raise ValueError(f"{label} response text is missing")
    path, _ = _resolve_ref(ref, f"{label}.response", base_dir)
    return path.read_text(encoding="utf-8")


def validate_trial_evidence(
    trial_evidence: Mapping[str, Any] | None,
    expected_identity: Mapping[str, Any],
    base_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Validate populated 64K cold trials and held-out code checks, separately from PPL."""
    diagnostic: dict[str, Any] = {"status": "UNREPORTED", "detail": "no independent correctness diagnostic"}
    if trial_evidence is None:
        return {"status": "UNGATED", "diagnostic": "trial evidence is absent",
                "correctness_diagnostic": diagnostic}
    if not isinstance(trial_evidence, Mapping) or trial_evidence.get("schema") != 1 or trial_evidence.get("protocol") != QUALITY_PROTOCOL:
        return {"status": "INVALID", "diagnostic": "unsupported trial evidence schema/protocol",
                "correctness_diagnostic": diagnostic}
    try:
        base = Path(base_dir).resolve() if base_dir is not None else None
        _identity_ok(trial_evidence.get("identity"), expected_identity, "trial")
        prompt = trial_evidence.get("prompt")
        if not isinstance(prompt, Mapping):
            raise LookupError("prompt occupancy evidence is missing")
        if prompt.get("expected_tokens") != EXPECTED_PROMPT_TOKENS or prompt.get("observed_tokens") != EXPECTED_PROMPT_TOKENS:
            raise ValueError("prompt must have exactly 65,536 native-observed tokens")
        if prompt.get("context_tokens", 0) < EXPECTED_PROMPT_TOKENS:
            raise ValueError("allocated context is smaller than the observed prompt")
        if prompt.get("count_source") != "engine_native":
            raise ValueError("prompt token count must come from native engine usage/log")
        if prompt.get("cold") is not True or prompt.get("cache_mode") != "disabled":
            raise ValueError("64K measurement must be a cold prompt with prefix cache disabled")
        prompt_hash = prompt.get("token_ids_sha256")
        if not _is_sha(prompt_hash):
            raise ValueError("exact rendered prompt token IDs require a SHA-256")
        repeats = trial_evidence.get("repeats")
        if not isinstance(repeats, list) or len(repeats) < MIN_REPEATS:
            raise LookupError(f"at least {MIN_REPEATS} completed repeats are required")
        repeat_ids: set[str] = set()
        run_ids: set[str] = set()
        for index, repeat in enumerate(repeats):
            label = f"repeat[{index}]"
            if not isinstance(repeat, Mapping):
                raise ValueError(f"{label} must be an object")
            repeat_id, run_id = repeat.get("repeat_id"), repeat.get("run_id")
            if not isinstance(repeat_id, str) or not repeat_id or repeat_id in repeat_ids:
                raise ValueError(f"{label} requires a unique repeat_id")
            if not isinstance(run_id, str) or not run_id or run_id in run_ids:
                raise ValueError(f"{label} requires a unique run_id")
            repeat_ids.add(repeat_id)
            run_ids.add(run_id)
            _load_json_ref(repeat.get("manifest_ref"), f"{label}.run_manifest", base)
            if repeat.get("observed_prompt_tokens") != EXPECTED_PROMPT_TOKENS or repeat.get("count_source") != "engine_native":
                raise ValueError(f"{label} lacks exact native 65,536 prompt count")
            if repeat.get("token_ids_sha256") != prompt_hash:
                raise ValueError(f"{label} prompt IDs differ from the trial prompt")
            if repeat.get("cold") is not True or repeat.get("cache_mode") != "disabled":
                raise ValueError(f"{label} is not a cold cache-disabled run")
            if repeat.get("finish_reason") != "stop":
                raise ValueError(f"{label} did not end naturally (finish_reason must be stop)")
            if repeat.get("error") not in (None, ""):
                raise ValueError(f"{label} reports an engine/request error")
            count = repeat.get("completion_tokens")
            if type(count) is not int or count <= 0:
                raise ValueError(f"{label} lacks a positive native completion-token count")
            text = _response_text(repeat, label, base)
            if not text.strip():
                raise ValueError(f"{label} response is empty")
        checks = trial_evidence.get("heldout_code_checks")
        if not isinstance(checks, list):
            raise LookupError("heldout_code_checks are missing")
        seen_cases: set[str] = set()
        for index, check in enumerate(checks):
            label = f"heldout_code_checks[{index}]"
            if not isinstance(check, Mapping):
                raise ValueError(f"{label} must be an object")
            case_id = check.get("case_id")
            if not isinstance(case_id, str) or not case_id or case_id in seen_cases:
                raise ValueError(f"{label} requires a unique case_id")
            seen_cases.add(case_id)
            if check.get("split") != "heldout" or check.get("category") != "code":
                raise ValueError(f"{label} must identify a held-out code case")
            if check.get("status") != "PASS":
                raise ValueError(f"{label} did not pass")
            if not isinstance(check.get("assertion"), str) or not check["assertion"].strip():
                raise ValueError(f"{label} requires the explicit assertion/check")
            _resolve_ref(check.get("evidence_ref"), f"{label}.evidence", base)
        if len(seen_cases) < MIN_HELDOUT_CODE_CHECKS:
            raise LookupError(f"at least {MIN_HELDOUT_CODE_CHECKS} distinct held-out code checks are required")
        raw_diag = trial_evidence.get("correctness_diagnostic")
        if raw_diag is not None:
            if not isinstance(raw_diag, Mapping) or raw_diag.get("status") not in ("PASS", "FAIL", "INCONCLUSIVE"):
                raise ValueError("correctness_diagnostic must report PASS, FAIL or INCONCLUSIVE")
            diagnostic = {"status": raw_diag["status"], "detail": raw_diag.get("detail", "")}
            if raw_diag.get("evidence_ref") is not None:
                _resolve_ref(raw_diag["evidence_ref"], "correctness_diagnostic.evidence", base)
        return {"status": "PASS", "diagnostic": "completed native-count 64K repeats and held-out code checks validated",
                "repeat_count": len(repeats), "heldout_code_check_count": len(seen_cases),
                "correctness_diagnostic": diagnostic}
    except LookupError as exc:
        return {"status": "UNGATED", "diagnostic": str(exc), "correctness_diagnostic": diagnostic}
    except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        return {"status": "FAIL", "diagnostic": str(exc), "correctness_diagnostic": diagnostic}
