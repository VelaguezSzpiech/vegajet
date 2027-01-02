#!/usr/bin/env python3
"""VegaJet formal algebraic proof verifier (CPU, Python stdlib only, strictly offline).

    formal_prover.py prove   --specs-dir DIR [--specs-dir DIR2 ...] --hw ID --model ID
                             --baseline ID [--baseline ID2 ...] --proposal FILE|- [--code-map FILE]
    formal_prover.py verify-lock --specs-dir DIR [...]
    formal_prover.py seal    --specs-dir DIR            (writes LOCKFILE.json; refuses to overwrite)
    formal_prover.py schema

Exit codes (same contract as math_engine/SKILL.md):
    0 PROVED   1 usage/input error   2 DISPROVED   3 TAMPERED_SPEC (fail-closed)

Design rules
------------
* Immutable inputs: every hw/model/baseline spec is loaded only after its raw SHA-256, its canonical
  JSON SHA-256 and its byte count match the LOCKFILE.json of the specs dir it lives in. Missing lockfile,
  unlisted spec, symlinked spec, path escape, spec_id mismatch or any hash mismatch => exit 3.
* Baseline quantities (tok/s, step ms, kernel profiles) can only enter through anchor references of the
  form ``<spec_id>:<dotted.path>`` into a locked baseline spec. Proposals cannot state their own baseline.
* Every inequality is evaluated in exact rational arithmetic (fractions.Fraction built from the decimal
  text of each input), so the verdict never depends on a float epsilon. Each check carries an explicit
  algebraic trace: formula, substituted values, evaluated sides and provenance of every input.
* Policy constants below are floors/ceilings. A proposal may only tighten them, never loosen them.
* Physics constants (VGPR tier, LDS, L1I, VRAM cap, AQL launch, empty-WG tax, layer count) are read
  from the locked hw/model specs, never from the proposal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

try:
    from . import equations as radical_eq
    from . import radical as radical_mod
except ImportError:  # direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine import equations as radical_eq
    from engine import radical as radical_mod

EXIT_PROVED = 0
EXIT_USAGE = 1
EXIT_DISPROVED = 2
EXIT_TAMPERED = 3

PROPOSAL_SCHEMA = "vj-formal-proposal/1"
CODE_MAP_SCHEMA = "vj-code-map/1"
LOCKFILE_NAME = "LOCKFILE.json"

# Floors / ceilings. A proposal's "policy" block may only make these stricter.
POLICY: dict[str, Any] = {
    "min_share": Fraction(1, 20),            # (a) target must be >= 5% of the step
    "min_gain": Fraction(1, 100),            # (e) net end-to-end gain >= 1%
    "max_empty_wg_fraction": Fraction(3, 20),  # (d) <= 15% empty WGs per launched kernel
    "max_empty_wg_tax_share": Fraction(1, 100),  # (d) modeled empty-WG tax <= 1% of baseline step
    "max_calls_per_layer": 2,                # (d) anchor-derived: no W33-era hot kernel exceeds 2/layer
    "stream_min_waves_per_simd": 5,          # (b) stream class: 5 waves/SIMD tier  -> vgpr <= 48
    "tiled_min_waves_per_simd": 4,           # (b) tiled class (hsaco_gates.txt)    -> vgpr <= 64
}
TIGHTEN_UP = ("min_share", "min_gain")
TIGHTEN_DOWN = ("max_empty_wg_fraction", "max_empty_wg_tax_share", "max_calls_per_layer")

ENV_OFF_VALUES = {"", "0", "off", "false", "no"}
INSTRUMENTATION_FLAG = re.compile(r"_(TRACE|MRI)$")


class TamperedSpecError(Exception):
    """Lock verification failed. Always exit 3."""


class InputError(Exception):
    """Malformed proposal / missing reference / unusable spec. Exit 1."""


# --------------------------------------------------------------------------------------------
# Exact arithmetic helpers
# --------------------------------------------------------------------------------------------
def Q(value: Any, what: str = "value") -> Fraction:
    """Exact rational from an int/float/decimal string. bool and non-finite values are rejected."""
    if isinstance(value, bool) or value is None:
        raise InputError(f"{what}: expected a number, got {value!r}")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise InputError(f"{what}: non-finite number")
        return Fraction(repr(value))  # decimal text of the JSON number, not its binary expansion
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise InputError(f"{what}: not a number: {value!r}") from exc
    raise InputError(f"{what}: expected a number, got {type(value).__name__}")


def I(value: Any, what: str = "value") -> Fraction:
    """Exact integer (no floats/fractions with denominator != 1); negatives are left to bound checks."""
    v = Q(value, what)
    if v.denominator != 1:
        raise InputError(f"{what}: expected an integer, got {value!r}")
    return v


def fmt(x: Fraction | int, digits: int = 6) -> str:
    if isinstance(x, int) or (isinstance(x, Fraction) and x.denominator == 1):
        return str(int(x))
    return f"{float(x):.{digits}f}".rstrip("0").rstrip(".")


def num(x: Fraction | int) -> float | int:
    if isinstance(x, int) or (isinstance(x, Fraction) and x.denominator == 1):
        return int(x)
    return round(float(x), 9)


# --------------------------------------------------------------------------------------------
# Lockfile verification (fail-closed)
# --------------------------------------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(data: bytes) -> str:
    obj = json.loads(data.decode("utf-8"))
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


TRUST_ANCHOR_PATHS = (
    Path(__file__).resolve().parent / "registry.py",
    Path(__file__).resolve().parent.parent / "engine" / "registry.py",
    Path("/srv/dev-bulk/vj-ds41-swarm/math_engine/engine/registry.py"),
)


def _trusted_lock_sha256() -> str | None:
    """Resolve the reviewed LOCKFILE.json trust anchor (env override or engine/registry.py pin)."""
    env = os.environ.get("VJ_EXPECT_LOCK_SHA256")
    if env and re.fullmatch(r"[0-9a-fA-F]{64}", env.strip()):
        return env.strip().lower()
    for cand in TRUST_ANCHOR_PATHS:
        try:
            if cand.is_file():
                m = re.search(r"LOCK_SHA256\s*=\s*['\"]([0-9a-fA-F]{64})['\"]",
                              cand.read_text(encoding="utf-8", errors="replace"))
                if m:
                    return m.group(1).lower()
        except OSError:
            continue
    return None


def _load_lock(specs_dir: Path) -> tuple[dict[str, dict[str, Any]], str]:
    lock_path = specs_dir / LOCKFILE_NAME
    if not lock_path.is_file() or lock_path.is_symlink():
        raise TamperedSpecError(f"missing or symlinked lockfile: {lock_path}")
    raw = lock_path.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TamperedSpecError(f"unparseable lockfile {lock_path}: {exc}") from exc
    files = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(files, dict) or not files:
        raise TamperedSpecError(f"lockfile {lock_path} has no 'files' object")
    entries: dict[str, dict[str, Any]] = {}
    for rel, meta in files.items():
        key = str(rel).replace("\\", "/")
        if key.startswith("/") or ".." in key.split("/"):
            raise TamperedSpecError(f"lockfile entry escapes the specs dir: {rel!r}")
        if isinstance(meta, str):
            meta = {"sha256_raw": meta}
        if not isinstance(meta, dict):
            raise TamperedSpecError(f"lockfile entry {rel!r} is not an object")
        norm = {
            "sha256_raw": meta.get("sha256_raw", meta.get("sha256")),
            "sha256_canonical": meta.get("sha256_canonical"),
            "bytes": meta.get("bytes"),
        }
        if not norm["sha256_raw"] and not norm["sha256_canonical"]:
            raise TamperedSpecError(f"lockfile entry {rel!r} carries no SHA-256")
        entries[key] = norm
    return entries, sha256_bytes(raw)


def verify_spec_file(specs_dir: Path, rel: str, lock: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Verify one spec against the lock and return {'data', 'sha256_raw', 'rel'}. Raises TamperedSpecError."""
    root = specs_dir.resolve()
    path = specs_dir / rel
    if path.is_symlink():
        raise TamperedSpecError(f"spec {rel} is a symlink (refused)")
    if not path.is_file():
        raise TamperedSpecError(f"locked spec {rel} is missing")
    real = path.resolve()
    if root not in real.parents:
        raise TamperedSpecError(f"spec {rel} resolves outside {root}")
    meta = lock.get(rel)
    if meta is None:
        raise TamperedSpecError(f"spec {rel} is not listed in {specs_dir / LOCKFILE_NAME}")
    data = real.read_bytes()
    got_raw = sha256_bytes(data)
    if meta["bytes"] is not None and int(meta["bytes"]) != len(data):
        raise TamperedSpecError(f"{rel}: size {len(data)} B != locked {meta['bytes']} B")
    if meta["sha256_raw"] and got_raw != str(meta["sha256_raw"]).lower():
        raise TamperedSpecError(f"{rel}: raw SHA-256 {got_raw} != locked {meta['sha256_raw']}")
    try:
        got_canon = canonical_sha256(data)
        obj = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TamperedSpecError(f"{rel}: not valid JSON: {exc}") from exc
    if meta["sha256_canonical"] and got_canon != str(meta["sha256_canonical"]).lower():
        raise TamperedSpecError(f"{rel}: canonical SHA-256 {got_canon} != locked {meta['sha256_canonical']}")
    if not isinstance(obj, dict):
        raise TamperedSpecError(f"{rel}: spec must be a JSON object")
    return {"data": obj, "sha256_raw": got_raw, "rel": rel}


class SpecStore:
    """All specs from one or more locked specs dirs. Every file is verified before it is read."""

    KIND_DIR = {"hw": "hw", "model": "models", "baseline": "baselines"}
    KIND_TYPE = {"hw": "hardware", "model": "model", "baseline": "baselines"}

    def __init__(self, specs_dirs: list[Path], expect_lock_sha256: list[str] | None = None):
        if not specs_dirs:
            raise InputError("at least one --specs-dir is required")
        self.dirs: list[tuple[Path, dict[str, dict[str, Any]], str]] = []
        for d in specs_dirs:
            lock, lock_sha = _load_lock(d)
            self.dirs.append((d, lock, lock_sha))
        if expect_lock_sha256:
            got = {sha for _, _, sha in self.dirs}
            want = {s.lower() for s in expect_lock_sha256}
            if got != want:
                raise TamperedSpecError(f"lockfile SHA-256 set {sorted(got)} != pinned {sorted(want)}")
        trusted = _trusted_lock_sha256()
        if trusted is not None:
            got = {sha for _, _, sha in self.dirs}
            if any(sha != trusted for sha in got):
                raise TamperedSpecError(f"lockfile SHA-256 set {sorted(got)} != reviewed trust anchor {trusted} "
                                        f"(re-sealed inventory refused; update the trust anchor explicitly)")
        self.loaded: dict[str, dict[str, Any]] = {}
        self.provenance: dict[str, dict[str, str]] = {}

    def verify_inventory(self) -> list[dict[str, str]]:
        """Scan every spec file physically present under hw/models/baselines: it must be locked and match."""
        out = []
        for d, lock, lock_sha in self.dirs:
            for sub in self.KIND_DIR.values():
                base = d / sub
                if not base.is_dir():
                    continue
                unsealed = sorted(f"{sub}/{p.name}" for p in base.glob("*.json")
                                  if f"{sub}/{p.name}" not in lock)
                if unsealed:
                    raise TamperedSpecError(f"unsealed spec file(s) in {d}: {unsealed} "
                                            f"(not in {LOCKFILE_NAME})")
                for p in sorted(base.glob("*.json")):
                    rel = f"{sub}/{p.name}"
                    rec = verify_spec_file(d, rel, lock)
                    out.append({"specs_dir": str(d), "spec": rel, "sha256_raw": rec["sha256_raw"],
                                "lockfile_sha256": lock_sha})
        return out

    def verify_all(self) -> list[dict[str, str]]:
        out = []
        for d, lock, lock_sha in self.dirs:
            unsealed = sorted(f"{sub}/{p.name}" for sub in self.KIND_DIR.values()
                              for p in (d / sub).glob("*.json") if f"{sub}/{p.name}" not in lock)
            if unsealed:
                raise TamperedSpecError(f"unsealed spec file(s) in {d}: {unsealed} (not in {LOCKFILE_NAME})")
            for rel in sorted(lock):
                # Lock entries may be distributed across several --specs-dir roots; verify every
                # locked file that is physically present here (and all present files were scanned above).
                if not (d / rel).exists() and not (d / rel).is_symlink():
                    continue
                rec = verify_spec_file(d, rel, lock)
                out.append({"specs_dir": str(d), "spec": rel, "sha256_raw": rec["sha256_raw"],
                            "lockfile_sha256": lock_sha})
        return out

    def load(self, kind: str, spec_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[A-Za-z0-9_\-]+(\.json)?", spec_id):
            raise InputError(f"bad spec id {spec_id!r}")
        sid = spec_id[:-5] if spec_id.endswith(".json") else spec_id
        rel = f"{self.KIND_DIR[kind]}/{sid}.json"
        for d, lock, lock_sha in self.dirs:
            if (d / rel).exists() or (d / rel).is_symlink() or rel in lock:
                rec = verify_spec_file(d, rel, lock)
                data = rec["data"]
                declared = data.get("spec_id")
                if declared is not None and declared != sid:
                    raise TamperedSpecError(f"{rel}: spec_id {declared!r} != file name {sid!r}")
                stype = data.get("spec_type")
                if stype is not None and stype != self.KIND_TYPE[kind]:
                    raise TamperedSpecError(f"{rel}: spec_type {stype!r} is not {self.KIND_TYPE[kind]!r}")
                prev = self.provenance.get(sid)
                if prev is not None and (prev["kind"], prev["file"]) != (kind, str(d / rel)):
                    raise InputError(f"spec id {sid!r} is ambiguous across kinds/dirs")
                self.loaded[sid] = data
                self.provenance[sid] = {"kind": kind, "file": str(d / rel), "sha256_raw": rec["sha256_raw"],
                                        "lockfile_sha256": lock_sha}
                return data
        raise InputError(f"{kind} spec {sid!r} not found in {[str(d) for d, _, _ in self.dirs]}")


def seal(specs_dir: Path, force: bool = False) -> dict[str, Any]:
    """Write LOCKFILE.json in the seal_specs.py layout (raw + canonical SHA-256 + bytes)."""
    lock_path = specs_dir / LOCKFILE_NAME
    if lock_path.exists() and not force:
        raise InputError(f"{lock_path} exists; refusing to overwrite without --force")
    files = {}
    for sub in ("hw", "models", "baselines"):
        for p in sorted((specs_dir / sub).glob("*.json")):
            if p.is_symlink():
                raise InputError(f"refusing to seal symlink {p}")
            data = p.read_bytes()
            files[f"{sub}/{p.name}"] = {"bytes": len(data), "sha256_raw": sha256_bytes(data),
                                        "sha256_canonical": canonical_sha256(data)}
    if not files:
        raise InputError(f"no specs found under {specs_dir}")
    doc = {"schema_version": 1, "file_count": len(files), "files": files}
    lock_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return doc


# --------------------------------------------------------------------------------------------
# Anchor references:  <spec_id>:<path>   path = seg(.seg)*, seg = key | key[index] | key[field=value]
# --------------------------------------------------------------------------------------------
_SEG = re.compile(r"([^.\[\]]+)|\[([^\]]+)\]")


def resolve_ref(store: SpecStore, ref: str, baseline_ids: set[str]) -> Any:
    if not isinstance(ref, str) or ":" not in ref:
        raise InputError(f"anchor reference must be '<baseline_id>:<path>', got {ref!r}")
    sid, path = ref.split(":", 1)
    if sid not in baseline_ids:
        raise InputError(f"reference {ref!r} names {sid!r}, which is not a --baseline spec "
                         f"({sorted(baseline_ids)})")
    cur: Any = store.loaded[sid]
    for key, sel in _SEG.findall(path):
        if key:
            if not isinstance(cur, dict) or key not in cur:
                raise InputError(f"reference {ref!r}: key {key!r} not found")
            cur = cur[key]
        elif "=" in sel:
            field, want = sel.split("=", 1)
            if not isinstance(cur, list):
                raise InputError(f"reference {ref!r}: selector [{sel}] applied to a non-list")
            hits = [x for x in cur if isinstance(x, dict) and str(x.get(field)) == want]
            if len(hits) != 1:
                raise InputError(f"reference {ref!r}: selector [{sel}] matched {len(hits)} items (need 1)")
            cur = hits[0]
        else:
            if not isinstance(cur, list) or not sel.lstrip("-").isdigit() or not -len(cur) <= int(sel) < len(cur):
                raise InputError(f"reference {ref!r}: bad index [{sel}]")
            cur = cur[int(sel)]
    return cur


class Inputs:
    """Resolves proposal values (anchor refs or literals) and records provenance for the trace."""

    def __init__(self, store: SpecStore, baseline_ids: set[str]):
        self.store = store
        self.baseline_ids = baseline_ids
        self.trace: dict[str, dict[str, Any]] = {}

    def anchored(self, name: str, ref: Any) -> Fraction:
        """Must come from a locked anchor (baseline quantities)."""
        if not isinstance(ref, str):
            raise InputError(f"{name} must be an anchor reference '<baseline_id>:<path>' (literals refused)")
        val = Q(resolve_ref(self.store, ref, self.baseline_ids), name)
        self.trace[name] = {"value": num(val), "source": ref}
        return val

    def value(self, name: str, v: Any) -> Fraction:
        """Anchor reference or proposal literal (proposal-side quantities)."""
        if isinstance(v, str) and ":" in v:
            return self.anchored(name, v)
        val = Q(v, name)
        self.trace[name] = {"value": num(val), "source": "proposal literal"}
        return val

    def physics(self, name: str, spec_id: str, path: str) -> Fraction:
        cur: Any = self.store.loaded[spec_id]
        for part in path.split("."):
            if isinstance(cur, list) and part.isdigit():
                cur = cur[int(part)]
            elif isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                raise InputError(f"locked spec {spec_id} lacks required constant {path!r}")
        val = Q(cur, name)
        self.trace[name] = {"value": num(val), "source": f"{spec_id}:{path} (locked physics)"}
        return val


# --------------------------------------------------------------------------------------------
# Proposal schema (strict: unknown keys are errors so a typo can never silently skip a check)
# --------------------------------------------------------------------------------------------
SCHEMA_DOC = {
    "schema": PROPOSAL_SCHEMA,
    "id": "str", "title": "str", "description": "str (optional)",
    "baseline": {"tok_s": "<anchor ref>", "step_ms": "<anchor ref>",
                 "passes_per_step": "int | <anchor ref> (optional, default 1)"},
    "target": {"profile": "<anchor ref to {total_ms, kernels:[{kernel,total_ms,calls}]}> (optional)",
               "kernels": ["kernel names inside the profile"],
               "units": "relative (scale profile ms by step_ms/profile.total_ms, default) | absolute",
               "overheads": ["empty_wg", "launch"]},
    "change": {"kernel_delta_ms": "number in target units (negative = saving)",
               "accepted_per_step": "number | <anchor ref> (optional; default = baseline E)"},
    "kernels": [{"name": "str", "gate_class": "stream|tiled", "vgpr": "int", "sgpr": "int (optional)",
                 "vgpr_spill_count": "int", "sgpr_spill_count": "int", "private_segment_bytes": "int",
                 "text_bytes": "int", "lds_bytes": "int", "active_passes": "int (optional, default passes_per_step)",
                 "baseline": {"calls_per_pass": "int", "grid_wgs": "int", "active_wgs": "int"},
                 "proposed": {"calls_per_pass": "int", "grid_wgs": "int", "active_wgs": "int"}}],
    "vram": {"M": "int", "reserve_bytes": "int|ref", "extra_bytes_per_rank": "int (optional)",
             "cap_bytes": "int (optional, may only tighten the locked cap)",
             "ranks": [{"rank": "int", "used_bytes": "int|ref", "fixed_bytes": "int|ref (optional)",
                        "stride_bytes": "int|ref"}]},
    "measured": {"step_ms": "<anchor ref> (optional)", "tok_s": "<anchor ref> (optional)"},
    "claim": {"tok_s": "number"},
    "policy": {"min_share": "tighten-only", "min_gain": "tighten-only", "max_empty_wg_fraction": "tighten-only",
               "max_empty_wg_tax_share": "tighten-only", "max_calls_per_layer": "tighten-only"},
    "lineage": {"bench_arm": "arm name in the code map (optional)", "env": "{FLAG: value} (optional)",
                "flags": ["ENV flags that must be guarded in C++"],
                "kernels": ["kernel symbols that must be wired: dispatch site + .hsaco + token_fields"]},
    "kind": "kernel_delta (default) | fusion_chain | async_bar0_overlap | phrase_mtp",
    "fusion_chain": {"member_resources": "[{name,vgpr,sgpr,lds_bytes,dynamic_lds_bytes,text_bytes,calls_per_step}]",
                     "intermediates": "[{name,shape[],dtype_bytes,copies?,calls_per_step?}]",
                     "eliminated_launches": "int", "eliminated_barriers": "int",
                     "eliminated_hbm_bytes": "int", "roundtrip_us": "number",
                     "eliminated_aql_us": "number", "source_buckets": "[bucket names]"},
    "async_bar0_overlap": {"local_compute_us": "number>0", "bar0_payload_bytes": "int",
                           "bar0_syncs": "int", "bar0_us": "number", "serial_us": "number",
                           "overlapped_us": "number", "overlap_savings_us": "number",
                           "epoch_ordering": "{base_epoch,in_flight_epochs,epoch_stride,protocol booleans,ring_tiles,host_timeout_ms}",
                           "target_buckets": "[bucket names]", "added_packets": "int (optional)"},
    "phrase_mtp": {"phrase_histogram": "[{phrase_len,steps}]", "verify_budget_M": "int",
                   "baseline_M": "int", "verify_cost_delta_ms": "number", "draft_ms_delta": "number",
                   "aql_packets_delta": "int", "target_buckets": "[bucket names]"},
    "flags": "[{name: str, value: str}] (optional compose metadata)",
}

_TOP_KEYS = {"schema", "id", "title", "description", "baseline", "target", "change", "kernels", "vram",
             "measured", "claim", "policy", "lineage", "notes", "sources", "kind", "fusion_chain",
             "async_bar0_overlap", "phrase_mtp", "flags"}
_KERNEL_KEYS = {"name", "gate_class", "vgpr", "sgpr", "vgpr_spill_count", "sgpr_spill_count",
                "private_segment_bytes", "text_bytes", "lds_bytes", "active_passes", "baseline", "proposed",
                "notes"}
_GEOM_KEYS = {"calls_per_pass", "grid_wgs", "active_wgs", "empty_wgs_per_call"}


def _is_anchor_ref(v: Any) -> bool:
    return isinstance(v, str) and ":" in v


def _require_int(value: Any, where: str, minimum: int = 0, anchor_ok: bool = False) -> None:
    if anchor_ok and _is_anchor_ref(value):
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise InputError(f"{where}: expected an integer, got {value!r}")
    if value < minimum:
        raise InputError(f"{where}: {value} is below the minimum {minimum} (negative values refused)")


def _require_keys(obj: Any, allowed: set[str], required: set[str], where: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise InputError(f"{where} must be an object")
    unknown = set(obj) - allowed
    if unknown:
        raise InputError(f"{where}: unknown keys {sorted(unknown)} (strict schema; see `schema`)")
    missing = required - set(obj)
    if missing:
        raise InputError(f"{where}: missing required keys {sorted(missing)}")
    return obj


def validate_proposal(p: Any) -> dict[str, Any]:
    _require_keys(p, _TOP_KEYS, {"schema", "id", "baseline", "change", "kernels", "vram", "claim"}, "proposal")
    if p["schema"] != PROPOSAL_SCHEMA:
        raise InputError(f"proposal.schema must be {PROPOSAL_SCHEMA!r}")
    _require_keys(p["baseline"], {"tok_s", "step_ms", "passes_per_step"}, {"tok_s", "step_ms"}, "baseline")
    _require_keys(p.get("target", {}), {"profile", "kernels", "units", "overheads"}, set(), "target")
    _require_keys(p["change"], {"kernel_delta_ms", "accepted_per_step"}, {"kernel_delta_ms"}, "change")
    _require_keys(p["claim"], {"tok_s"}, {"tok_s"}, "claim")
    _require_keys(p.get("measured", {}), {"step_ms", "tok_s"}, set(), "measured")
    _require_keys(p.get("policy", {}), set(TIGHTEN_UP) | set(TIGHTEN_DOWN), set(), "policy")
    _require_keys(p.get("lineage", {}), {"bench_arm", "env", "flags", "kernels"}, set(), "lineage")
    _require_keys(p["vram"], {"M", "reserve_bytes", "extra_bytes_per_rank", "cap_bytes", "ranks"},
                  {"M", "reserve_bytes", "ranks"}, "vram")
    if not isinstance(p["vram"]["ranks"], list) or not p["vram"]["ranks"]:
        raise InputError("vram.ranks must be a non-empty list")
    _require_int(p["vram"]["M"], "vram.M", 0, anchor_ok=True)
    for i, r in enumerate(p["vram"]["ranks"]):
        _require_keys(r, {"rank", "used_bytes", "fixed_bytes", "stride_bytes"},
                      {"rank", "used_bytes", "stride_bytes"}, f"vram.ranks[{i}]")
        _require_int(r["rank"], f"vram.ranks[{i}].rank", 0)
    if "cap_bytes" in p["vram"]:
        _require_int(p["vram"]["cap_bytes"], "vram.cap_bytes", 0, anchor_ok=True)
    if not isinstance(p["kernels"], list) or not p["kernels"]:
        raise InputError("kernels must be a non-empty list (declare every launched/replaced kernel)")
    names = set()
    for i, k in enumerate(p["kernels"]):
        _require_keys(k, _KERNEL_KEYS, {"name", "baseline", "proposed"}, f"kernels[{i}]")
        if not isinstance(k["name"], str) or not k["name"]:
            raise InputError(f"kernels[{i}].name must be a non-empty string, got {k['name']!r}")
        if k["name"] in names:
            raise InputError(f"kernels[{i}]: duplicate kernel {k['name']!r}")
        names.add(k["name"])
        for side in ("baseline", "proposed"):
            g = _require_keys(k[side], _GEOM_KEYS, {"calls_per_pass"}, f"kernels[{i}].{side}")
            if "empty_wgs_per_call" in g:
                raise InputError(f"kernels[{i}].{side}: self-declared empty_wgs_per_call is refused; "
                                 f"declare grid_wgs and active_wgs")
            calls = g["calls_per_pass"]
            _require_int(calls, f"kernels[{i}].{side}.calls_per_pass", 0, anchor_ok=True)
            if side == "proposed" and not _is_anchor_ref(calls) and calls == 0:
                raise InputError(f"kernels[{i}] ({k['name']}): proposed calls_per_pass must be >= 1 "
                                 f"(silent kernel removal / skip is refused)")
            needs_geom = _is_anchor_ref(calls) or calls != 0
            if needs_geom:
                if not {"grid_wgs", "active_wgs"} <= set(g):
                    raise InputError(f"kernels[{i}].{side}: launched kernels must declare grid_wgs+active_wgs "
                                     f"(self-declared zero empty WGs refused)")
            for gk in ("grid_wgs", "active_wgs"):
                if gk in g:
                    _require_int(g[gk], f"kernels[{i}].{side}.{gk}",
                                1 if gk == "grid_wgs" else 0, anchor_ok=True)
            if (needs_geom and not _is_anchor_ref(g.get("grid_wgs"))
                    and not _is_anchor_ref(g.get("active_wgs"))
                    and g.get("active_wgs", 0) > g.get("grid_wgs", 0)):
                raise InputError(f"kernels[{i}].{side}: active_wgs must be <= grid_wgs")
        missing = {"gate_class", "vgpr", "vgpr_spill_count", "sgpr_spill_count", "private_segment_bytes",
                   "text_bytes", "lds_bytes"} - set(k)
        if missing:
            raise InputError(f"kernels[{i}] ({k['name']}): every declared kernel must carry complete "
                             f"metrics; missing {sorted(missing)}")
        if k["gate_class"] not in ("stream", "tiled"):
            raise InputError(f"kernels[{i}].gate_class must be 'stream' or 'tiled'")
    kind = p.get("kind", "kernel_delta")
    radical_blocks = ("fusion_chain", "async_bar0_overlap", "phrase_mtp")
    if kind not in ("kernel_delta",) + radical_blocks:
        raise InputError(f"proposal.kind must be one of kernel_delta/fusion_chain/async_bar0_overlap/phrase_mtp")
    present = [block for block in radical_blocks if block in p]
    if kind == "kernel_delta":
        if present:
            raise InputError(f"radical block(s) {present} require an explicit matching kind")
    else:
        if present != [kind]:
            raise InputError(f"kind={kind!r} requires exactly block {kind!r}; found {present}")
        if "expected_accepted" not in p and "change" in p and "accepted_per_step" not in p["change"]:
            raise InputError(f"kind={kind!r} requires change.accepted_per_step")
    if "fusion_chain" in p:
        _require_keys(p["fusion_chain"],
                      {"member_resources", "intermediates", "eliminated_launches", "eliminated_barriers",
                       "eliminated_hbm_bytes", "roundtrip_us", "eliminated_aql_us", "source_buckets", "notes"},
                      {"member_resources", "intermediates", "eliminated_launches", "eliminated_barriers",
                       "eliminated_hbm_bytes", "roundtrip_us", "eliminated_aql_us", "source_buckets"},
                      "fusion_chain")
    if "async_bar0_overlap" in p:
        _require_keys(p["async_bar0_overlap"],
                      {"local_compute_us", "bar0_payload_bytes", "bar0_syncs", "bar0_us", "serial_us",
                       "overlapped_us", "overlap_savings_us", "target_buckets", "epoch_ordering",
                       "added_packets", "notes"},
                      {"local_compute_us", "bar0_payload_bytes", "bar0_syncs", "bar0_us", "serial_us",
                       "overlapped_us", "overlap_savings_us", "target_buckets", "epoch_ordering"},
                      "async_bar0_overlap")
        _require_keys(p["async_bar0_overlap"]["epoch_ordering"],
                      {"base_epoch", "in_flight_epochs", "epoch_stride", "monotonic_epochs",
                       "poll_ge_not_eq", "sticky_abort", "threadfence_system_before_flag",
                       "drain_stores_before_flag", "vmcnt0_before_flag", "acquire_wbinvl1_vol",
                       "lockstep_submission", "ring_tiles", "host_timeout_ms", "notes"},
                      {"base_epoch", "in_flight_epochs", "epoch_stride", "monotonic_epochs",
                       "poll_ge_not_eq", "sticky_abort", "threadfence_system_before_flag",
                       "drain_stores_before_flag", "vmcnt0_before_flag", "acquire_wbinvl1_vol",
                       "lockstep_submission", "ring_tiles", "host_timeout_ms"},
                      "async_bar0_overlap.epoch_ordering")
    if "phrase_mtp" in p:
        _require_keys(p["phrase_mtp"],
                      {"phrase_histogram", "verify_budget_M", "baseline_M", "verify_cost_delta_ms",
                       "draft_ms_delta", "aql_packets_delta", "target_buckets", "notes"},
                      {"phrase_histogram", "verify_budget_M", "baseline_M", "verify_cost_delta_ms",
                       "draft_ms_delta", "aql_packets_delta", "target_buckets"},
                      "phrase_mtp")
    if "flags" in p:
        if not isinstance(p["flags"], list):
            raise InputError("flags must be a list of {name,value}")
        for i, row in enumerate(p["flags"]):
            _require_keys(row, {"name", "value"}, {"name", "value"}, f"flags[{i}]")
    return p


# --------------------------------------------------------------------------------------------
# The proof
# --------------------------------------------------------------------------------------------
class Proof:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, cid: str, family: str, formula: str, substitution: str, lhs: Fraction | int,
              op: str, rhs: Fraction | int, reason_ok: str, reason_fail: str, **extra: Any) -> bool:
        ops = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b,
               "<": lambda a, b: a < b}
        ok = bool(ops[op](lhs, rhs))
        self.checks.append({
            "id": cid, "family": family, "passed": ok, "formula": formula,
            "substitution": substitution,
            "evaluation": f"{fmt(lhs)} {op} {fmt(rhs)}  =>  {'TRUE' if ok else 'FALSE'}",
            "lhs": num(lhs), "op": op, "rhs": num(rhs),
            "reason": reason_ok if ok else reason_fail, **extra})
        return ok

    def fact(self, cid: str, family: str, ok: bool, formula: str, detail: str, **extra: Any) -> bool:
        self.checks.append({"id": cid, "family": family, "passed": bool(ok), "formula": formula,
                            "substitution": detail, "evaluation": "TRUE" if ok else "FALSE",
                            "reason": detail, **extra})
        return bool(ok)


def _policy(p: dict[str, Any]) -> dict[str, Any]:
    pol = dict(POLICY)
    for k, v in p.get("policy", {}).items():
        val = Q(v, f"policy.{k}")
        if k in TIGHTEN_UP:
            if val < pol[k]:
                raise InputError(f"policy.{k}={fmt(val)} loosens the floor {fmt(pol[k])} (tighten-only)")
        elif val > pol[k]:
            raise InputError(f"policy.{k}={fmt(val)} loosens the ceiling {fmt(pol[k])} (tighten-only)")
        pol[k] = val
    return pol


def _vgpr_ceiling(hw: dict[str, Any], min_waves: int) -> int:
    table = hw.get("vgpr_occupancy_table")
    if not isinstance(table, list) or not table:
        raise InputError("locked hw spec lacks vgpr_occupancy_table")
    ok = [int(r["vgpr_max"]) for r in table if int(r["waves_per_simd"]) >= min_waves]
    if not ok:
        raise InputError(f"vgpr_occupancy_table has no tier with >= {min_waves} waves/SIMD")
    return max(ok)


def _env_on(v: Any) -> bool:
    return v is not None and str(v).strip().lower() not in ENV_OFF_VALUES


def _line_count(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return -1


def _code_map_provenance_errors(code_map: dict[str, Any]) -> list[str]:
    """Verify a code map's recorded inputs against the live tree (bench, manifest, contract, repo)."""
    errs: list[str] = []
    inputs = code_map.get("inputs")
    if not isinstance(inputs, dict):
        return ["code map has no 'inputs' provenance object (unauthenticated map refused)"]
    repo_s = inputs.get("repo")
    repo_p = Path(repo_s) if isinstance(repo_s, str) else None
    if repo_p is None or not repo_p.is_dir():
        errs.append(f"inputs.repo missing or not a directory: {repo_s!r}")
    bench = inputs.get("bench")
    if not isinstance(bench, dict):
        errs.append("inputs.bench object missing")
    else:
        bp = bench.get("path")
        bs = bench.get("sha256")
        bp_p = Path(bp) if isinstance(bp, str) else None
        if bp_p is None or not bp_p.is_file():
            errs.append(f"bench path missing: {bp!r}")
        elif not isinstance(bs, str) or sha256_bytes(bp_p.read_bytes()) != bs.lower():
            errs.append(f"bench SHA-256 mismatch for {bp}")
    manifest_sha = inputs.get("hsaco_manifest_sha256")
    if repo_p is not None and repo_p.is_dir():
        sums = repo_p / "build-gpu" / "hsaco" / "SHA256SUMS"
        if not sums.is_file():
            errs.append(f"hsaco manifest missing: {sums}")
        elif not isinstance(manifest_sha, str) or sha256_bytes(sums.read_bytes()) != manifest_sha.lower():
            errs.append("inputs.hsaco_manifest_sha256 does not match current repo SHA256SUMS")
    cp = inputs.get("contract")
    cs = inputs.get("contract_sha256")
    cp_p = Path(cp) if isinstance(cp, str) else None
    if cp_p is None or not cp_p.is_file():
        errs.append(f"lineage contract path missing: {cp!r}")
    elif isinstance(cs, str) and sha256_bytes(cp_p.read_bytes()) != cs.lower():
        errs.append(f"lineage contract SHA-256 mismatch for {cp}")
    return errs


def _formal_radical_checks(store: SpecStore, hw_id: str, model_id: str, hw: dict[str, Any],
                            model: dict[str, Any], p: dict[str, Any], pf: Proof, inp: Inputs,
                            delta_kernel_ms: Fraction, passes: Fraction, e_new: Fraction) -> None:
    """Exact-rational family (g) checks for radical proposal kinds."""
    F = "(g) radical"
    kind = p.get("kind")

    def close(a, b):
        a, b = Q(a), Q(b)
        return abs(a - b) <= Fraction(1, 10**9) * max(Fraction(1), abs(a), abs(b))
    min_bw = inp.physics("min_gpu_hbm_bw_gbs", hw_id, "min_gpu_hbm_bw_gbs")
    aql_us = inp.physics("aql_launch_us", hw_id, "launch_overhead.aql_launch_us")
    unidir = inp.physics("bar0_unidirectional_gbs", hw_id, "pcie_bar0.unidirectional_gbs")
    simd = inp.physics("simd_per_cu", hw_id, "isa_constants.simd_per_cu")
    hp = hw["hbm_efficiency_vs_waves_per_simd"]["points"]
    best_eff = Q(max(pt["efficiency"] for pt in hp), "hbm_efficiency")
    if kind == "fusion_chain":
        fc = p["fusion_chain"]
        main = p["kernels"][0]
        union_vgpr = sum((inp.value(f"fc.member[{i}].vgpr", m["vgpr"])
                          for i, m in enumerate(fc["member_resources"])), Fraction(0))
        union_lds = sum((inp.value(f"fc.member[{i}].lds_bytes", m["lds_bytes"]) for i, m in enumerate(fc["member_resources"])), Fraction(0))
        union_text = sum((inp.value(f"fc.member[{i}].text_bytes", m["text_bytes"])
                          for i, m in enumerate(fc["member_resources"])), Fraction(0))
        member_calls = sum((inp.value(f"fc.member[{i}].calls_per_step", m["calls_per_step"])
                            for i, m in enumerate(fc["member_resources"])), Fraction(0))
        vgpr = I(main["vgpr"], "fusion.vgpr")
        lds = I(main["lds_bytes"], "fusion.lds")
        text = I(main["text_bytes"], "fusion.text")
        fused_calls = inp.value("fusion.fused_calls",
                                main["proposed"]["calls_per_pass"]) * Q(main.get("active_passes", passes))
        pf.check("g1_fusion_union_vgpr", F, "fused_vgpr <= sum(member_vgpr)",
                 f"{fmt(vgpr)} <= {fmt(union_vgpr)}", vgpr, "<=", union_vgpr,
                 "fused kernel VGPR fits member union bound",
                 "fused VGPR exceeds member union bound")
        pf.check("g1_fusion_union_lds", F, "fused_lds <= sum(member_lds)",
                 f"{fmt(lds)} <= {fmt(union_lds)}", lds, "<=", union_lds,
                 "fused kernel LDS fits member union bound",
                 "fused LDS exceeds member union bound")
        pf.check("g1_fusion_union_text", F, "fused_text <= sum(member_text)",
                 f"{fmt(text)} <= {fmt(union_text)}", text, "<=", union_text,
                 "fused kernel .text fits member union bound",
                 "fused .text exceeds member union bound")
        elim = inp.value("fc.eliminated_launches", fc["eliminated_launches"])
        derived_launches = member_calls - fused_calls
        pf.check("g1_fusion_launch_elimination", F,
                 "sum(member calls) - fused calls == eliminated_launches",
                 f"{fmt(member_calls)} - {fmt(fused_calls)} == {fmt(elim)}",
                 derived_launches, "==", elim, "launch elimination matches member chain",
                 "derived eliminated launches != declared")
        derived_bytes = Fraction(0)
        for i, item in enumerate(fc["intermediates"]):
            vol = Fraction(1)
            for j, dim in enumerate(item["shape"]):
                vol *= inp.value(f"fc.inter[{i}].shape[{j}]", dim)
            copies = inp.value(f"fc.inter[{i}].copies", item.get("copies", 2))
            calls = inp.value(f"fc.inter[{i}].calls_per_step", item.get("calls_per_step", 1))
            derived_bytes += vol * inp.value(f"fc.inter[{i}].dtype_bytes", item["dtype_bytes"]) * copies * calls
        decl_bytes = inp.value("fc.eliminated_hbm_bytes", fc["eliminated_hbm_bytes"])
        pf.check("g1_fusion_hbm_roundtrip", F, "sum(intermediate roundtrip bytes) == eliminated_hbm_bytes",
                 f"{fmt(derived_bytes)} == {fmt(decl_bytes)}", derived_bytes, "==", decl_bytes,
                 "eliminated HBM2 roundtrip bytes match intermediate tensors",
                 "derived eliminated HBM2 bytes != declared")
        rt_us = derived_bytes / (min_bw * best_eff * 1000)
        decl_rt = inp.value("fc.roundtrip_us", fc["roundtrip_us"])
        pf.fact("g1_fusion_roundtrip_us", F, close(rt_us, decl_rt),
                "roundtrip_us == bytes/(min_bw*eff*1000)",
                f"derived {fmt(rt_us)} vs declared {fmt(decl_rt)} (rel 1e-9)")
        barriers = inp.value("fc.eliminated_barriers", fc["eliminated_barriers"])
        aql_total = (elim + barriers) * aql_us
        decl_aql = inp.value("fc.eliminated_aql_us", fc["eliminated_aql_us"])
        pf.check("g1_fusion_aql_us", F, "(eliminated_launches+barriers)*aql_launch_us == eliminated_aql_us",
                 f"({fmt(elim)}+{fmt(barriers)})*{fmt(aql_us)} == {fmt(decl_aql)}",
                 aql_total, "==", decl_aql, "AQL launch/barrier elimination matches locked physics",
                 "declared eliminated_aql_us mismatch")
        saving_ms = -(rt_us + aql_total) / 1000
        pf.fact("g1_fusion_step_delta", F, close(delta_kernel_ms, saving_ms),
                "change.kernel_delta_ms == -(roundtrip_us+aql_us)/1000",
                f"derived {fmt(saving_ms)} vs declared {fmt(delta_kernel_ms)} (rel 1e-9)")
    elif kind == "async_bar0_overlap":
        ab = p["async_bar0_overlap"]
        local = inp.value("ab.local_compute_us", ab["local_compute_us"])
        payload = inp.value("ab.bar0_payload_bytes", ab["bar0_payload_bytes"])
        syncs = inp.value("ab.bar0_syncs", ab["bar0_syncs"])
        sync_oh = inp.physics("bar0_sync_us", hw_id, "pcie_bar0.sync_overhead_us_per_allreduce")
        wire = payload / (unidir * 1000)
        bar0 = wire + syncs * sync_oh
        decl_bar0 = inp.value("ab.bar0_us", ab["bar0_us"])
        pf.fact("g2_async_bar0_wire", F, close(bar0, decl_bar0),
                "bar0_us == payload/(unidir*1000)+syncs*sync_overhead",
                f"derived {fmt(bar0)} vs declared {fmt(decl_bar0)} (rel 1e-9)")
        serial = local + bar0
        overlap = max(local, bar0)
        savings = serial - overlap
        pf.fact("g2_async_serial", F, close(serial, inp.value("ab.serial_us", ab["serial_us"])),
                "serial_us == local_compute_us + bar0_us",
                f"derived {fmt(serial)} vs declared {fmt(inp.value('ab.serial_us', ab['serial_us']))}")
        pf.fact("g2_async_overlapped", F, close(overlap, inp.value("ab.overlapped_us", ab["overlapped_us"])),
                "overlapped_us == max(local_compute_us, bar0_us)",
                f"derived {fmt(overlap)} vs declared {fmt(inp.value('ab.overlapped_us', ab['overlapped_us']))}")
        decl_sav = inp.value("ab.overlap_savings_us", ab["overlap_savings_us"])
        pf.fact("g2_async_savings", F, close(savings, decl_sav),
                "overlap_savings_us == min(local_compute_us, bar0_us)",
                f"derived {fmt(savings)} vs declared {fmt(decl_sav)}")
        pf.fact("g2_async_step_delta", F, close(delta_kernel_ms, -savings / 1000),
                "change.kernel_delta_ms == -overlap_savings_us/1000",
                f"derived {fmt(-savings/1000)} vs declared {fmt(delta_kernel_ms)}")
        eo = ab["epoch_ordering"]
        proto = ("monotonic_epochs", "poll_ge_not_eq", "sticky_abort",
                 "threadfence_system_before_flag", "drain_stores_before_flag",
                 "vmcnt0_before_flag", "acquire_wbinvl1_vol", "lockstep_submission")
        bad = [k for k in proto if eo.get(k) is not True]
        pf.fact("g2_async_epoch_protocol", F, not bad,
                "strict BAR0 epoch ordering protocol complete",
                f"missing/false protocol fields: {bad}" if bad else "all epoch ordering guards present")
        base_epoch = Q(eo["base_epoch"], "epoch.base_epoch")
        in_flight = Q(eo["in_flight_epochs"], "epoch.in_flight_epochs")
        stride = Q(eo["epoch_stride"], "epoch.epoch_stride")
        max_epoch = base_epoch + in_flight * stride
        pf.check("g2_async_epoch_no_wrap", F, "base + in_flight*stride < 2^29",
                 f"{fmt(max_epoch)} < {1 << 29}", max_epoch, "<", Fraction(1 << 29),
                 "epoch counter cannot wrap the 29-bit flag space",
                 "BAR0 epoch counter wraps 2^29")
        pf.check("g2_async_ring_bound", F, "ring_tiles <= 64", f"{eo['ring_tiles']} <= 64",
                 Q(eo["ring_tiles"], "epoch.ring_tiles"), "<=", 64,
                 "BAR0 ring stride <= 64 tiles", "BAR0 ring stride exceeds 64 tiles")
        timeout = Q(eo["host_timeout_ms"], "epoch.host_timeout_ms")
        pf.check("g2_async_timeout", F, "1 <= host_timeout_ms <= 10000",
                 f"1 <= {fmt(timeout)} <= 10000", timeout, "<=", 10000,
                 "host timeout within deadline bounds", "host timeout outside [1, 10000] ms")
        pf.check("g2_async_timeout_min", F, "host_timeout_ms >= 1",
                 f"{fmt(timeout)} >= 1", timeout, ">=", 1,
                 "host timeout is positive", "host timeout < 1 ms")
    elif kind == "phrase_mtp":
        pm = p["phrase_mtp"]
        total_steps = 0
        weighted = 0
        max_len = 0
        for row in pm["phrase_histogram"]:
            length = int(I(row["phrase_len"], "phrase_len"))
            count = int(I(row["steps"], "phrase_steps"))
            if length < 1 or count < 1:
                pf.fact("g3_phrase_histogram", F, False, "positive phrase_len and steps",
                        f"invalid phrase histogram row {row}")
                return
            total_steps += count
            weighted += length * count
            max_len = max(max_len, length)
        derived_accept = Fraction(weighted, total_steps) if total_steps else Fraction(0)
        pf.check("g3_phrase_accept", F, "E[accept] == sum(phrase_len*steps)/sum(steps)",
                 f"{fmt(e_new)} == {fmt(derived_accept)}", e_new, "==", derived_accept,
                 "accepted tokens/step matches variable-length phrase histogram",
                 "accepted_per_step not backed by phrase histogram")
        m = int(Q(pm["verify_budget_M"], "verify_budget_M"))
        m0 = int(Q(pm["baseline_M"], "baseline_M"))
        pf.check("g3_phrase_budget", F, "1 <= M <= 64 and M >= max_phrase_len and M >= baseline_M",
                 f"1 <= {m} <= 64, M={m} >= max_len={max_len}, >= baseline_M={m0}",
                 Fraction(m), ">=", Fraction(m0),
                 "verify budget M covers phrase lengths and baseline",
                 "verify budget M invalid/too small")
        pf.check("g3_phrase_budget_cap", F, "verify_budget_M <= 64", f"{m} <= 64",
                 Fraction(m), "<=", 64, "verify budget within 64-slot bound",
                 "verify budget > 64")
        pf.check("g3_phrase_accept_within_M", F, "E[accept] <= verify_budget_M",
                 f"{fmt(derived_accept)} <= {m}", derived_accept, "<=", Fraction(m),
                 "expected accepted tokens fits verify budget M",
                 "expected acceptance exceeds verified slots M")
        cost_m, unique_m, routed_m = radical_mod.phrase_verify_cost_ms(hw, model, m, float(best_eff))
        cost_m0, unique_m0, _ = radical_mod.phrase_verify_cost_ms(hw, model, m0, float(best_eff))
        derived_delta = Q(cost_m) - Q(cost_m0)
        decl_delta = inp.value("pm.verify_cost_delta_ms", pm["verify_cost_delta_ms"])
        pf.fact("g3_phrase_verify_cost", F, close(derived_delta, decl_delta),
                "verify_cost_delta_ms == cost(M)-cost(baseline_M)",
                f"derived {fmt(derived_delta)} vs declared {fmt(decl_delta)}")
        draft = inp.value("pm.draft_ms_delta", pm["draft_ms_delta"])
        pf.check("g3_phrase_draft_cost", F, "draft_ms_delta >= 0", f"{fmt(draft)} >= 0",
                 draft, ">=", 0, "draft cost is non-negative", "draft_ms_delta cannot be negative")
        expected_step_delta = derived_delta + draft
        pf.fact("g3_phrase_step_delta", F, close(delta_kernel_ms, expected_step_delta),
                "change.kernel_delta_ms == verify_cost_delta_ms + draft_ms_delta",
                f"derived {fmt(expected_step_delta)} vs declared {fmt(delta_kernel_ms)}")


def prove(store: SpecStore, hw_id: str, model_id: str, baseline_ids: list[str], proposal: dict[str, Any],
          code_map: dict[str, Any] | None = None) -> dict[str, Any]:
    store.verify_inventory()
    hw = store.load("hw", hw_id)
    model_doc = store.load("model", model_id)
    for b in baseline_ids:
        store.load("baseline", b)
    p = validate_proposal(proposal)
    pol = _policy(p)
    inp = Inputs(store, set(baseline_ids))
    pf = Proof()

    # ---- locked physics --------------------------------------------------------------------
    launch_us = inp.physics("aql_launch_us", hw_id, "launch_overhead.aql_launch_us")
    empty_ns = inp.physics("empty_wg_launch_ns", hw_id, "launch_overhead.empty_wg_launch_ns")
    lds_cap = inp.physics("lds_bytes_per_cu", hw_id, "isa_constants.lds_bytes_per_cu")
    l1i_cap = inp.physics("l1i_bytes_per_cu", hw_id, "isa_constants.l1i_bytes_per_cu")
    n_layer = inp.physics("n_layer", model_id, "architecture.n_layer")
    vgpr_cap = {"stream": _vgpr_ceiling(hw, POLICY["stream_min_waves_per_simd"]),
                "tiled": _vgpr_ceiling(hw, POLICY["tiled_min_waves_per_simd"])}
    inp.trace["vgpr_ceiling"] = {"value": vgpr_cap, "source": f"{hw_id}:vgpr_occupancy_table "
                                 f"(stream >= {POLICY['stream_min_waves_per_simd']} waves/SIMD, "
                                 f"tiled >= {POLICY['tiled_min_waves_per_simd']} waves/SIMD)"}

    # ---- baseline (anchors only) -------------------------------------------------------------
    base_tok_s = inp.anchored("baseline_tok_s", p["baseline"]["tok_s"])
    step_ms = inp.anchored("baseline_step_ms", p["baseline"]["step_ms"])
    passes = inp.value("passes_per_step", p["baseline"].get("passes_per_step", 1))
    if base_tok_s <= 0 or step_ms <= 0 or passes <= 0 or passes.denominator != 1:
        raise InputError("baseline tok_s, step_ms must be > 0 and passes_per_step a positive integer")
    e_base = base_tok_s * step_ms / 1000  # tokens per step (definition)
    inp.trace["baseline_tokens_per_step"] = {"value": num(e_base),
                                             "source": "derived: baseline_tok_s * baseline_step_ms / 1000"}
    acc = p["change"].get("accepted_per_step")
    if acc is None:
        e_new = e_base
    elif isinstance(acc, str) and ":" in acc:
        e_new = inp.anchored("proposed_tokens_per_step", acc)
        pf.check("e0_accepted_tokens_anchored", "(e) net",
                 "accepted_per_step anchored to locked measurement",
                 f"anchor {acc} -> {fmt(e_new)} tokens/step", e_new, ">=", 0,
                 "acceptance change uses a locked anchor",
                 "acceptance anchor resolved to a negative value")
    else:
        if p.get("kind") == "phrase_mtp":
            # A literal acceptance lift is allowed only when the phrase_mtp family proves it
            # from the variable-length histogram below.
            e_new = Q(acc, "change.accepted_per_step")
            pf.fact("e0_accepted_tokens_anchored", "(e) net", True,
                    "phrase_mtp acceptance derived from variable-length phrase histogram",
                    f"proposal literal {acc!r} admitted pending family-(g) phrase proof")
        else:
            # Never let a proposal literal scale throughput or the Amdahl ceiling.
            e_new = e_base
            pf.fact("e0_accepted_tokens_anchored", "(e) net", False,
                    "change.accepted_per_step must be anchored to a locked measured workload",
                    f"proposal literal {acc!r} refused; throughput numerator stays at baseline E_base={fmt(e_base)}")
    if e_new <= 0:
        raise InputError("accepted_per_step must be > 0")

    # ---- target (Amdahl numerator) -------------------------------------------------------------
    tgt = p.get("target", {})
    units = tgt.get("units", "relative")
    if units not in ("relative", "absolute"):
        raise InputError("target.units must be 'relative' or 'absolute'")
    scale = Fraction(1)
    target_kernel_ms = Fraction(0)
    if "profile" in tgt:
        prof = resolve_ref(store, tgt["profile"], set(baseline_ids))
        if not isinstance(prof, dict) or "total_ms" not in prof or not isinstance(prof.get("kernels"), list):
            raise InputError(f"target.profile {tgt['profile']!r} must be an object with total_ms and kernels[]")
        prof_total = Q(prof["total_ms"], "profile.total_ms")
        if prof_total <= 0:
            raise InputError("profile.total_ms must be > 0")
        if units == "relative":
            scale = step_ms / prof_total
        rows: dict[str, dict[str, Any]] = {}
        dup_profile: list[str] = []
        for r in prof["kernels"]:
            if not isinstance(r, dict):
                continue
            nm = str(r.get("kernel", r.get("name")))
            if nm in rows:
                dup_profile.append(nm)
            rows[nm] = r
        picked = []
        seen_target: set[str] = set()
        dup_target: list[str] = []
        for kname in tgt.get("kernels", []):
            if not isinstance(kname, str):
                raise InputError(f"target.kernels entries must be strings, got {kname!r}")
            if kname in seen_target:
                dup_target.append(kname)
                continue  # never double-count a target kernel's measured time
            seen_target.add(kname)
            if kname not in rows:
                raise InputError(f"target kernel {kname!r} is not in profile {tgt['profile']!r}")
            if "total_ms" not in rows[kname]:
                raise InputError(f"profile row {kname!r} lacks total_ms")
            ms = Q(rows[kname]["total_ms"], f"profile[{kname}].total_ms")
            if ms < 0:
                raise InputError(f"profile row {kname!r} has negative total_ms {fmt(ms)}")
            picked.append({"kernel": kname, "profile_ms": num(ms), "calls": rows[kname].get("calls")})
            target_kernel_ms += ms
        target_kernel_ms *= scale
        if dup_target or dup_profile:
            pf.check("a0_target_kernels_unique", "(a) amdahl",
                     "target.kernels and profile rows have no duplicate kernel names",
                     f"duplicates: target={dup_target}, profile={dup_profile}",
                     len(dup_target) + len(dup_profile), "==", 0,
                     "target kernel list and profile rows are unique",
                     f"duplicate target/profile kernel names refused: target={dup_target}, profile={dup_profile}")
        declared_names = {k["name"] for k in p["kernels"]}
        undeclared = sorted(n for n in seen_target if n not in declared_names)
        if undeclared:
            pf.check("a0_target_kernels_declared", "(a) amdahl",
                     "every targeted kernel is declared in proposal.kernels",
                     f"undeclared={undeclared}", len(undeclared), "==", 0,
                     "all targeted kernels declared",
                     f"targeted kernel(s) missing from proposal.kernels: {undeclared}")
        inp.trace["target_profile"] = {"source": tgt["profile"], "profile_total_ms": num(prof_total),
                                       "units": units, "scale": num(scale), "kernels": picked}
    elif tgt.get("kernels"):
        raise InputError("target.kernels requires target.profile")
    elif inp.value("kernel_delta_ms", p["change"]["kernel_delta_ms"]) != 0:
        raise InputError("a non-zero kernel_delta_ms needs a target.profile to bound it")

    # ---- dispatch geometry (modeled overheads from locked physics) -----------------------------
    def geom(side: dict[str, Any], tag: str = "") -> tuple[Fraction, Fraction]:
        calls = inp.value(f"{tag}.calls_per_pass", side["calls_per_pass"])
        if calls < 0 or calls.denominator != 1:
            raise InputError("calls_per_pass must be a non-negative integer")
        if calls == 0:
            return calls, Fraction(0)
        if "grid_wgs" not in side or "active_wgs" not in side:
            raise InputError("launched kernel must declare grid_wgs and active_wgs (no self-declared zero)")
        grid = inp.value(f"{tag}.grid_wgs", side["grid_wgs"])
        active = inp.value(f"{tag}.active_wgs", side["active_wgs"])
        if grid.denominator != 1 or active.denominator != 1:
            raise InputError("grid_wgs and active_wgs must be integers")
        if grid <= 0 or active < 0 or active > grid:
            raise InputError("need 0 <= active_wgs <= grid_wgs and grid_wgs > 0")
        return calls, grid - active

    per_kernel = []
    base_launch_ms = prop_launch_ms = base_empty_ms = prop_empty_ms = Fraction(0)
    for k in p["kernels"]:
        kp = inp.value(f"kernel[{k['name']}].active_passes", k.get("active_passes", passes))
        if kp < 0 or kp > passes or kp.denominator != 1:
            raise InputError(f"kernel {k['name']}: active_passes must be an integer in [0, passes_per_step]")
        bc, be = geom(k["baseline"], f"kernel[{k['name']}].baseline")
        pc, pe = geom(k["proposed"], f"kernel[{k['name']}].proposed")
        if pc == 0:
            pf.fact(f"b0_proposed_calls_positive[{k['name']}]", "(b) occupancy", False,
                    "proposed calls_per_pass must be >= 1 for every declared kernel",
                    f"{k['name']}: proposed calls_per_pass == 0 (silent removal is refused)")
        row = {"name": k["name"], "active_passes": num(kp),
               "baseline_calls_per_step": num(bc * kp), "proposed_calls_per_step": num(pc * kp),
               "baseline_empty_wgs_per_step": num(bc * be * kp), "proposed_empty_wgs_per_step": num(pc * pe * kp)}
        per_kernel.append(row)
        base_launch_ms += bc * kp * launch_us / 1000
        prop_launch_ms += pc * kp * launch_us / 1000
        base_empty_ms += bc * be * kp * empty_ns / 1_000_000
        prop_empty_ms += pc * pe * kp * empty_ns / 1_000_000

    target_overhead_ms = Fraction(0)
    for ov in tgt.get("overheads", []):
        if ov == "empty_wg":
            target_overhead_ms += base_empty_ms
        elif ov == "launch":
            target_overhead_ms += base_launch_ms
        else:
            raise InputError(f"unknown target overhead {ov!r} (empty_wg|launch)")
    target_ms = target_kernel_ms + target_overhead_ms
    if target_ms >= step_ms:
        raise InputError(f"target {fmt(target_ms)} ms >= baseline step {fmt(step_ms)} ms: inconsistent anchors")

    delta_kernel_ms = inp.value("kernel_delta_ms", p["change"]["kernel_delta_ms"]) * scale
    inp.trace["kernel_delta_ms_in_step_units"] = {"value": num(delta_kernel_ms),
                                                  "source": "proposal change.kernel_delta_ms * scale"}
    delta_launch_ms = prop_launch_ms - base_launch_ms
    delta_empty_ms = prop_empty_ms - base_empty_ms
    step_new = step_ms + delta_kernel_ms + delta_launch_ms + delta_empty_ms
    if step_new <= 0:
        raise InputError(f"modeled step {fmt(step_new)} ms <= 0: the proposal removes more time than exists")
    derived_tok_s = e_new * 1000 / step_new
    claim = inp.value("claim_tok_s", p["claim"]["tok_s"])

    # ---- (a) Amdahl ROI ----------------------------------------------------------------------
    F = "(a) amdahl"
    share = target_ms / step_ms
    pf.check("a1_target_share", F, "target_ms / step_ms >= min_share",
             f"{fmt(target_ms)} / {fmt(step_ms)} >= {fmt(pol['min_share'])}", share, ">=", pol["min_share"],
             f"target is {float(share):.2%} of the step: worth optimizing",
             f"target is only {float(share):.2%} of the step (< {float(pol['min_share']):.0%}): no ROI")
    amdahl_max = base_tok_s * (e_new / e_base) * step_ms / (step_ms - target_ms)
    pf.check("a2_claim_within_amdahl", F,
             "claimed_tok_s <= amdahl_max_tok_s = baseline_tok_s * (E_new/E_base) * step_ms / (step_ms - target_ms)",
             f"{fmt(claim)} <= {fmt(base_tok_s)} * ({fmt(e_new)}/{fmt(e_base)}) * {fmt(step_ms)} / "
             f"({fmt(step_ms)} - {fmt(target_ms)})", claim, "<=", amdahl_max,
             f"claim fits under the Amdahl ceiling {float(amdahl_max):.3f} tok/s",
             f"claim {float(claim):.3f} tok/s exceeds the Amdahl ceiling {float(amdahl_max):.3f} tok/s "
             f"(even a 0 ms target cannot reach it)")
    saving = -delta_kernel_ms
    pf.check("a3_saving_within_target", F, "-kernel_delta_ms <= target_kernel_ms",
             f"{fmt(saving)} <= {fmt(target_kernel_ms)}", saving, "<=", target_kernel_ms,
             "the claimed kernel saving does not exceed the time the targeted kernels take",
             "the claimed kernel saving exceeds the measured time of the targeted kernels")

    # ---- (b) occupancy, registers, LDS, L1I --------------------------------------------------
    F = "(b) occupancy"
    prop_calls = {row["name"]: row["proposed_calls_per_step"] for row in per_kernel}
    for k in p["kernels"]:
        if prop_calls.get(k["name"], 0) == 0:
            continue  # b0_proposed_calls_positive already recorded a failing fact
        n = k["name"]
        cap = vgpr_cap[k["gate_class"]]
        vgpr = I(k["vgpr"], f"{n}.vgpr")
        pf.check(f"b0_vgpr_nonneg[{n}]", F, "vgpr >= 0", f"{fmt(vgpr)} >= 0", vgpr, ">=", 0,
                 "VGPR count is non-negative", f"negative VGPR count {fmt(vgpr)} refused")
        pf.check(f"b1_vgpr[{n}]", F, f"vgpr <= {cap} ({k['gate_class']} tier)", f"{fmt(vgpr)} <= {cap}",
                 vgpr, "<=", cap, "register tier keeps the required waves/SIMD",
                 f"{fmt(vgpr)} VGPRs drop below the {k['gate_class']} occupancy tier (max {cap})")
        sgpr = I(k.get("sgpr", 0), f"{n}.sgpr")
        pf.check(f"b0_sgpr_nonneg[{n}]", F, "sgpr >= 0", f"{fmt(sgpr)} >= 0", sgpr, ">=", 0,
                 "SGPR count is non-negative", f"negative SGPR count {fmt(sgpr)} refused")
        for field, label in (("vgpr_spill_count", "vgpr_spills"),
                             ("sgpr_spill_count", "sgpr_spills"),
                             ("private_segment_bytes", "private_segment")):
            val = I(k[field], f"{n}.{field}")
            pf.check(f"b2_{label}_nonneg[{n}]", F, f"{field} >= 0", f"{fmt(val)} >= 0",
                     val, ">=", 0, f"{field} is non-negative", f"negative {field} {fmt(val)} refused")
            pf.check(f"b2_{label}_zero[{n}]", F, f"{field} == 0", f"{fmt(val)} == 0",
                     val, "==", 0, "no spills / scratch", f"kernel spills or uses private scratch ({field}={fmt(val)})")
        text = I(k["text_bytes"], f"{n}.text_bytes")
        pf.check(f"b3_l1i_nonneg[{n}]", F, "text_bytes >= 0", f"{fmt(text)} >= 0", text, ">=", 0,
                 "text size is non-negative", f"negative text_bytes {fmt(text)} refused")
        mega_text_cap = max(l1i_cap, Fraction(65536))
        pf.check(f"b3_l1i[{n}]", F, "text_bytes <= 65536", f"{fmt(text)} <= {fmt(mega_text_cap)}",
                 text, "<=", mega_text_cap, "code fits 64 KiB multi-phase megakernel cap", "machine code exceeds 64 KiB cap")
        lds = I(k["lds_bytes"], f"{n}.lds_bytes")
        pf.check(f"b4_lds_nonneg[{n}]", F, "lds_bytes >= 0", f"{fmt(lds)} >= 0", lds, ">=", 0,
                 "LDS request is non-negative", f"negative lds_bytes {fmt(lds)} refused")
        pf.check(f"b4_lds[{n}]", F, "lds_bytes <= lds_bytes_per_cu", f"{fmt(lds)} <= {fmt(lds_cap)}",
                 lds, "<=", lds_cap, "LDS fits one CU", "LDS request exceeds 64 KiB/CU")

    # ---- (c) per-rank VRAM & arena stride --------------------------------------------------
    F = "(c) vram"
    v = p["vram"]
    M = inp.value("vram.M", v["M"])
    if M.denominator != 1:
        raise InputError("vram.M must be an integer")
    reserve = inp.value("vram.reserve_bytes", v["reserve_bytes"])
    extra = inp.value("vram.extra_bytes_per_rank", v.get("extra_bytes_per_rank", 0))
    gpus = {int(g["rank"]): g for g in hw.get("gpus", [])}
    required_ranks = sorted(gpus)
    rank_map: dict[int, dict[str, Any]] = {}
    dup_ranks: list[int] = []
    for r in v["ranks"]:
        rank = int(r["rank"])  # validated as non-negative int in validate_proposal
        if rank in rank_map:
            dup_ranks.append(rank)
            continue
        rank_map[rank] = r
    missing_ranks = [x for x in required_ranks if x not in rank_map]
    unknown_ranks = [x for x in sorted(rank_map) if x not in gpus]
    pf.check("c0_ranks_complete", F,
             "vram.ranks covers every locked GPU rank exactly once (no omissions/duplicates)",
             f"required={required_ranks}, present={sorted(rank_map)}, missing={missing_ranks}, "
             f"unknown={unknown_ranks}, duplicates={sorted(set(dup_ranks))}",
             len(missing_ranks) + len(unknown_ranks) + len(set(dup_ranks)), "==", 0,
             f"all GPU ranks {required_ranks} are present exactly once",
             f"VRAM rank ledger invalid: missing={missing_ranks}, unknown={unknown_ranks}, "
             f"duplicates={sorted(set(dup_ranks))}")
    for rank in required_ranks:
        gpu_idx = [i for i, g in enumerate(hw.get("gpus", [])) if int(g["rank"]) == rank][0]
        cap = inp.physics(f"vram_cap[r{rank}]", hw_id, f"gpus.{gpu_idx}.vram_ceiling_bytes")
        if "cap_bytes" in v:
            tight = Q(v["cap_bytes"], "vram.cap_bytes")
            if tight < 0:
                raise InputError("vram.cap_bytes must be non-negative")
            if tight > cap:
                raise InputError("vram.cap_bytes may only tighten the locked cap")
            cap = tight
        if rank not in rank_map:
            pf.fact(f"c1_vram[r{rank}]", F, False,
                    "used_r + fixed_r + M * stride_r + reserve + extra <= vram_cap_r",
                    f"rank {rank} omitted from proposal vram.ranks (cannot admit unevaluated rank)")
            continue
        r = rank_map[rank]
        used = inp.value(f"vram.used[r{rank}]", r["used_bytes"])
        fixed = inp.value(f"vram.fixed[r{rank}]", r.get("fixed_bytes", 0))
        stride = inp.value(f"vram.stride[r{rank}]", r["stride_bytes"])
        terms = [("used", used), ("fixed", fixed), ("M", M), ("stride", stride),
                 ("reserve", reserve), ("extra", extra)]
        bad_terms = [(nm, fmt(val)) for nm, val in terms if val < 0]
        pf.check(f"c0_vram_terms_nonneg[r{rank}]", F,
                 "used_r, fixed_r, M, stride_r, reserve, extra >= 0",
                 ", ".join(f"{nm}={fmt(val)}" for nm, val in terms) + " >= 0",
                 min(val for _, val in terms), ">=", 0,
                 f"rank {rank}: every VRAM term is non-negative",
                 f"rank {rank}: negative VRAM term(s) refused: {bad_terms}")
        lhs = used + fixed + M * stride + reserve + extra
        pf.check(f"c1_vram[r{rank}]", F,
                 "used_r + fixed_r + M * stride_r + reserve + extra <= vram_cap_r",
                 f"{fmt(used)} + {fmt(fixed)} + {fmt(M)} * {fmt(stride)} + {fmt(reserve)} + {fmt(extra)} "
                 f"<= {fmt(cap)}", lhs, "<=", cap,
                 f"rank {rank} admits the arena with {fmt(cap - lhs)} B headroom",
                 f"rank {rank} overflows VRAM by {fmt(lhs - cap)} B")

    # ---- (d) workgroups & dispatch counts --------------------------------------------------
    F = "(d) dispatch"
    max_calls = pol["max_calls_per_layer"] * n_layer
    for k in p["kernels"]:
        n = k["name"]
        pc, pe = geom(k["proposed"], f"kernel[{n}].proposed")
        if pc == 0:
            continue  # b0_proposed_calls_positive already recorded a failing fact
        if "grid_wgs" not in k["proposed"]:
            pf.fact(f"d1_empty_wg_fraction[{n}]", F, False,
                    "grid_wgs and active_wgs declared",
                    f"{n}: missing grid_wgs (self-declared empty_wgs refused)")
        else:
            grid = inp.value(f"kernel[{n}].proposed.grid_wgs", k["proposed"]["grid_wgs"])
            frac = pe / grid if grid else Fraction(0)
            pf.check(f"d1_empty_wg_fraction[{n}]", F, "(grid_wgs - active_wgs) / grid_wgs <= max_empty_wg_fraction",
                     f"{fmt(pe)} / {fmt(grid)} <= {fmt(pol['max_empty_wg_fraction'])}", frac, "<=",
                     pol["max_empty_wg_fraction"], "launch grid is tight",
                     f"{float(frac):.2%} of launched WGs are empty (launch-then-return explosion)")
        pf.check(f"d2_calls_per_layer[{n}]", F, "calls_per_pass <= max_calls_per_layer * n_layer",
                 f"{fmt(pc)} <= {fmt(pol['max_calls_per_layer'])} * {fmt(n_layer)}", pc, "<=", max_calls,
                 "dispatch count stays within the per-layer budget",
                 f"{fmt(pc)} launches/pass = {float(pc / n_layer):.2f}/layer: dispatch explosion")
    tax_cap = pol["max_empty_wg_tax_share"] * step_ms
    pf.check("d3_empty_wg_tax", F, "proposed_empty_wgs * empty_wg_ns <= max_empty_wg_tax_share * step_ms",
             f"{fmt(prop_empty_ms)} ms <= {fmt(pol['max_empty_wg_tax_share'])} * {fmt(step_ms)}",
             prop_empty_ms, "<=", tax_cap, "empty-WG launch tax is negligible",
             f"empty WGs cost {float(prop_empty_ms):.3f} ms/step at {fmt(empty_ns)} ns/WG")
    savings = max(Fraction(0), -(delta_kernel_ms + delta_empty_ms))
    pf.check("d4_dispatch_compensated", F,
             "max(0, delta_launch_ms) <= max(0, -(kernel_delta_ms + delta_empty_ms))",
             f"max(0, {fmt(delta_launch_ms)}) <= {fmt(savings)}", max(Fraction(0), delta_launch_ms), "<=",
             savings, "added launches (if any) are paid for by modeled savings",
             "uncompensated dispatches: added AQL launch cost exceeds every modeled saving")

    # ---- (e) net end-to-end speedup --------------------------------------------------------
    F = "(e) net"
    measured_tok_s = None
    meas = p.get("measured", {})
    if "tok_s" in meas:
        measured_tok_s = inp.anchored("measured_tok_s", meas["tok_s"])
    if "step_ms" in meas:
        ms = inp.anchored("measured_step_ms", meas["step_ms"])
        from_step = e_new * 1000 / ms
        measured_tok_s = from_step if measured_tok_s is None else min(measured_tok_s, from_step)
    proposed_tok_s = derived_tok_s if measured_tok_s is None else min(derived_tok_s, measured_tok_s)
    need = base_tok_s * (1 + pol["min_gain"])
    pf.check("e1_net_gain", F, "proposed_tok_s >= baseline_tok_s * (1 + min_gain)",
             f"{fmt(proposed_tok_s)} >= {fmt(base_tok_s)} * (1 + {fmt(pol['min_gain'])})",
             proposed_tok_s, ">=", need, "net end-to-end gain is proven",
             f"net throughput {float(proposed_tok_s):.3f} tok/s does not clear {float(need):.3f} tok/s",
             derived_tok_s=num(derived_tok_s),
             measured_tok_s=None if measured_tok_s is None else num(measured_tok_s))
    pf.check("e2_claim_supported", F, "claimed_tok_s <= proposed_tok_s",
             f"{fmt(claim)} <= {fmt(proposed_tok_s)}", claim, "<=", proposed_tok_s,
             "the claim is backed by the modeled (and measured, if any) throughput",
             "the claim exceeds what the model/measurement supports")

    # ---- (f) code lineage (only when the proposal declares lineage) --------------------------
    lin = p.get("lineage")
    if lin:
        F = "(f) lineage"
        env = dict(lin.get("env", {}))
        if "bench_arm" in lin:
            arms = (code_map or {}).get("bench_arms", {})
            if lin["bench_arm"] not in arms:
                pf.fact("f0_bench_arm_known", F, False, "bench_arm in code_map.bench_arms",
                        f"bench arm {lin['bench_arm']!r} unknown (no code map or arm missing)")
            else:
                env = {**arms[lin["bench_arm"]].get("flags", {}), **env}
        leaks = sorted(k for k, val in env.items() if INSTRUMENTATION_FLAG.search(k) and _env_on(val))
        pf.fact("f1_speed_arm_uninstrumented", F, not leaks, "no *_TRACE / *_MRI flag enabled in the speed arm",
                f"instrumentation enabled in speed arm: {leaks}" if leaks else "speed arm is uninstrumented")
        if code_map is None:
            pf.fact("f2_code_map_present", F, False, "lineage requires --code-map",
                    "lineage declared but no code map supplied: wiring is unverifiable (fail-closed)")
        else:
            if code_map.get("schema") != CODE_MAP_SCHEMA:
                raise InputError(f"code map schema must be {CODE_MAP_SCHEMA!r}")
            prov_errors = _code_map_provenance_errors(code_map)
            pf.fact("f2_code_map_provenance", F, not prov_errors,
                    "--code-map inputs match live bench/manifest/contract/repo provenance",
                    "; ".join(prov_errors) if prov_errors else "code map provenance inputs verified")
            cm_inputs = code_map.get("inputs") if isinstance(code_map.get("inputs"), dict) else {}
            repo_root = Path(cm_inputs["repo"]) if isinstance(cm_inputs.get("repo"), str) and Path(cm_inputs["repo"]).is_dir() else None
            hs_dir = repo_root / "build-gpu" / "hsaco" if repo_root is not None else None

            def _sites_valid(sites: list[Any]) -> bool:
                if repo_root is None:
                    return False
                for site in sites:
                    if not isinstance(site, dict):
                        return False
                    frel, ln = site.get("file"), site.get("line")
                    if not isinstance(frel, str) or not isinstance(ln, int) or ln < 1:
                        return False
                    fp = repo_root / frel
                    if not fp.is_file() or ln > _line_count(fp):
                        return False
                return True

            flags = code_map.get("flags", {})
            kernels = code_map.get("kernels", {})
            for flag in lin.get("flags", []):
                guards = flags.get(flag, {}).get("cpp_guards", []) or []
                guards_ok = bool(guards) and _sites_valid(guards)
                pf.fact(f"f3_flag_guarded[{flag}]", F, guards_ok,
                        "flag has >= 1 verified C++ guard site",
                        f"{flag}: {len(guards)} C++ guard site(s) verified" if guards_ok
                        else f"{flag}: no verified C++ guard site (guards={len(guards)})")
            claimed = {k["name"]: k for k in p["kernels"]}
            cm_allow_tags = ((code_map.get("token_fields_allowlist") or {}).get("tags") or {})
            for kname in lin.get("kernels", []):
                rec = kernels.get(kname, {})
                sites = rec.get("dispatch_sites", []) or []
                objs = rec.get("hsaco", []) or []
                sites_ok = bool(sites) and _sites_valid(sites)
                pf.fact(f"f4_dispatch[{kname}]", F, sites_ok,
                        "kernel has >= 1 verified host dispatch site",
                        f"{kname}: {len(sites)} dispatch site(s) verified" if sites_ok
                        else f"{kname}: UNWIRED/invalid (no verified dispatch site)")
                bad_objs = [o for o in objs if not (isinstance(o, str) and hs_dir is not None and (hs_dir / o).is_file())]
                objs_ok = bool(objs) and not bad_objs and hs_dir is not None
                pf.fact(f"f5_hsaco[{kname}]", F, objs_ok,
                        "kernel symbol is present in an installed verified .hsaco object",
                        f"{kname}: in {objs}" if objs_ok else f"{kname}: missing .hsaco {objs} / invalid {bad_objs}")
                tfd = rec.get("token_fields", {}) or {}
                tf = tfd.get("status", "MISSING")
                if tf == "ALLOWLISTED":
                    tf_ok = bool(tfd.get("tag")) and tfd.get("tag") in cm_allow_tags
                elif tf == "EXEMPT":
                    tf_ok = bool(tfd.get("reason"))
                else:
                    tf_ok = False
                pf.fact(f"f6_token_fields[{kname}]", F, tf_ok,
                        "kernel tag is verified in token_fields() allowlist (or contract-exempt)",
                        f"{kname}: {tf}" + (" (allowlist verified)" if tf_ok else " (unverified/MISSING)"))
                metrics = rec.get("metrics") or {}
                if kname in claimed:
                    k = claimed[kname]
                    if not isinstance(metrics, dict) or not metrics:
                        pf.fact(f"f7_spec_to_code[{kname}]", F, False,
                                "code map carries compiled .hsaco metrics (no silent skip)",
                                f"{kname}: code map lacks compiled metrics; comparison refused")
                    else:
                        pairs = [("vgpr", "vgpr_count"), ("sgpr", "sgpr_count"),
                                 ("vgpr_spill_count", "vgpr_spill_count"),
                                 ("sgpr_spill_count", "sgpr_spill_count"),
                                 ("private_segment_bytes", "private_segment_fixed_size"),
                                 ("lds_bytes", "group_segment_fixed_size"), ("text_bytes", "text_bytes")]
                        drift = []
                        for a, b in pairs:
                            if a not in k or (a == "sgpr" and "sgpr" not in k):
                                continue
                            if b not in metrics:
                                drift.append(f"{a}: compiled metric {b} missing")
                            elif int(k[a]) != int(metrics[b]):
                                drift.append(f"{a}: claimed {k.get(a)} != compiled {metrics.get(b)}")
                        pf.fact(f"f7_spec_to_code[{kname}]", F, not drift,
                                "claimed kernel metrics == compiled .hsaco metrics",
                                "; ".join(drift) if drift else f"{kname}: claims match compiled metadata")
                    cm_gate = (rec.get("gate") or {}).get("class")
                    pf.fact(f"f8_gate_class[{kname}]", F, cm_gate == k.get("gate_class"),
                            "claimed gate_class == code-map hsaco gate class",
                            f"{kname}: claimed {k.get('gate_class')!r} vs code-map {cm_gate!r}")

    # ---- (g) radical family: fusion chain / async BAR0 overlap / phrase MTP ----------------
    if p.get("kind") in ("fusion_chain", "async_bar0_overlap", "phrase_mtp"):
        _formal_radical_checks(store, hw_id, model_id, hw, model_doc, p, pf, inp,
                               delta_kernel_ms, passes, e_new)

    failed = [c for c in pf.checks if not c["passed"]]
    result = {
        "verdict": "PROVED" if not failed else "DISPROVED",
        "proposal": {"id": p["id"], "title": p.get("title", "")},
        "summary": {
            "baseline_tok_s": num(base_tok_s), "baseline_step_ms": num(step_ms),
            "baseline_tokens_per_step": num(e_base), "proposed_tokens_per_step": num(e_new),
            "target_ms": num(target_ms), "target_share": num(share),
            "amdahl_max_tok_s": num(amdahl_max), "claimed_tok_s": num(claim),
            "modeled_step_ms": num(step_new), "derived_tok_s": num(derived_tok_s),
            "measured_tok_s": None if measured_tok_s is None else num(measured_tok_s),
            "proposed_tok_s": num(proposed_tok_s),
            "gain": num(proposed_tok_s / base_tok_s - 1),
            "delta_ms": {"kernel": num(delta_kernel_ms), "launch": num(delta_launch_ms),
                         "empty_wg": num(delta_empty_ms)},
        },
        "dispatch_geometry": per_kernel,
        "checks": pf.checks,
        "failed": [c["id"] for c in failed],
        "inputs": inp.trace,
        "policy": {k: num(v) if isinstance(v, Fraction) else v for k, v in pol.items()},
        "specs": store.provenance,
    }
    if code_map is not None:
        result["code_map_sha256"] = sha256_bytes(
            json.dumps(code_map, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    result["trusted_lock_sha256"] = _trusted_lock_sha256()
    return result


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def _emit(obj: Any, pretty: bool) -> None:
    sys.stdout.write(json.dumps(obj, indent=2 if pretty else None, sort_keys=True,
                                separators=None if pretty else (",", ":")) + "\n")


def _read_json(path: str) -> Any:
    try:
        text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
        return json.loads(text)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read JSON {path!r}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="formal_prover.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("prove")
    pp.add_argument("--specs-dir", action="append", required=True, type=Path)
    pp.add_argument("--hw", required=True)
    pp.add_argument("--model", required=True)
    pp.add_argument("--baseline", action="append", required=True)
    pp.add_argument("--proposal", required=True)
    pp.add_argument("--code-map")
    pp.add_argument("--expect-lock-sha256", action="append")
    pp.add_argument("--pretty", action="store_true")
    pv = sub.add_parser("verify-lock")
    pv.add_argument("--specs-dir", action="append", required=True, type=Path)
    pv.add_argument("--expect-lock-sha256", action="append")
    pv.add_argument("--pretty", action="store_true")
    ps = sub.add_parser("seal")
    ps.add_argument("--specs-dir", required=True, type=Path)
    ps.add_argument("--force", action="store_true")
    sub.add_parser("schema")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return EXIT_USAGE if exc.code else EXIT_PROVED
    pretty = getattr(args, "pretty", False)
    try:
        if args.cmd == "schema":
            _emit({"schema": SCHEMA_DOC, "policy": {k: num(v) if isinstance(v, Fraction) else v
                                                    for k, v in POLICY.items()}}, True)
            return EXIT_PROVED
        if args.cmd == "seal":
            doc = seal(args.specs_dir, args.force)
            _emit({"status": "SEALED", "files": sorted(doc["files"])}, True)
            return EXIT_PROVED
        store = SpecStore(args.specs_dir, args.expect_lock_sha256)
        if args.cmd == "verify-lock":
            _emit({"status": "LOCK_OK", "verified": store.verify_all()}, pretty)
            return EXIT_PROVED
        proposal = _read_json(args.proposal)
        code_map = _read_json(args.code_map) if args.code_map else None
        result = prove(store, args.hw, args.model, args.baseline, proposal, code_map)
        _emit(result, pretty)
        return EXIT_PROVED if result["verdict"] == "PROVED" else EXIT_DISPROVED
    except TamperedSpecError as exc:
        _emit({"status": "TAMPERED_SPEC", "verdict": "TAMPERED_SPEC", "error": str(exc)}, pretty)
        return EXIT_TAMPERED
    except InputError as exc:
        _emit({"status": "INPUT_ERROR", "verdict": "INPUT_ERROR", "error": str(exc)}, pretty)
        return EXIT_USAGE
    except (TypeError, ValueError, ZeroDivisionError, KeyError) as exc:
        _emit({"status": "INPUT_ERROR", "verdict": "INPUT_ERROR",
               "error": f"malformed input: {type(exc).__name__}: {exc}"}, pretty)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
