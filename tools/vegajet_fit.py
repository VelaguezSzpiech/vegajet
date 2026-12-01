#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vegajet fit -- model advisor (VJ-214).

Given a hardware profile (core/hw_profile.hpp schema 1) or a --cards
shorthand, plus a catalog JSON, rank the catalog models/quants that fit the
rig, with expected decode tok/s, quality retention and the catalog benchmark
score. Models that do not fit are listed with the reason.

The planner is imported from tools/vegajet_plan.py; this tool never copies
the solver. Standard library only.

Catalog trust
  The catalog is a plain JSON document. Integrity is checked with a detached
  SHA-256 manifest (``<catalog>.sha256`` or --manifest): either a
  ``sha256sum``-style line ``<hex>  <name>`` or a JSON manifest
  ``{"schema":"vegajet-catalog-sha256/1","files":{"<name>":"<hex>"}}``.
  Authenticity is checked with a detached Ed25519 signature
  (``<catalog>.sig`` or --sig) against the pinned keyring
  ``catalog/keys/pinned.json`` (override with --keys). The signature covers
  the canonical JSON bytes; any failure refuses the catalog with VJ-E0041.
  A present signature is always verified, and ``--require-signature`` fails
  when neither a manifest nor a signature was supplied. See
  docs/specs/MODEL_ADVISOR.md and catalog/README.md.

Examples
  python3 tools/vegajet_fit.py --cards mi50-32:3 --ram-gb 128 --ram-bw 40 \\
      --catalog tests/fixtures/fit/catalog.sample.json --goal coding
  python3 tools/vegajet_fit.py --profile hw_profile.json --catalog catalog.json \\
      --manifest catalog.json.sha256 --json
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


class FitError(Exception):
    """An input or verification failure with a stable catalogue code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def _load_planner():
    path = os.path.join(_HERE, "vegajet_plan.py")
    spec = importlib.util.spec_from_file_location("vegajet_plan", path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the planner from %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


plan_mod = _load_planner()
plan = plan_mod.plan

# Pinned catalog signing keys shipped with this build (key rotation = a new
# release with one more entry here; a catalog signed by an unknown id is
# refused). See catalog/README.md.
_PINNED_KEYRING = os.path.join(_ROOT, "catalog", "keys", "pinned.json")

# A detected card is matched to a planner GPU key by (CU count, VRAM GiB).
# pro-vii / radeon-vii share the mi50-16 planner row (same CU/VRAM/bandwidth).
_CARD_MAP = {
    (60, 32): "mi50-32",
    (60, 16): "mi50-16",
    (64, 32): "mi60",
    (64, 16): "mi25",
    (120, 32): "mi100",
}
_CARD_MAP_KEYS = sorted(_CARD_MAP)
_SPEED_FLOORS = [i / 20.0 for i in range(20)]  # 0.00 .. 0.95


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(path, catalog_path):
    """Return the digest a manifest assigns to the catalog basename, or fail."""
    name = os.path.basename(catalog_path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        doc = json.loads(text)
    except ValueError:
        doc = None
    if isinstance(doc, dict) and isinstance(doc.get("files"), dict):
        files = doc["files"]
        if name in files:
            return str(files[name]).lower()
        if "*" in files:
            return str(files["*"]).lower()
        raise FitError("VJ-E0038", "manifest %s has no entry for %s" % (path, name))
    for token in text.replace("\n", " ").split():
        token = token.strip()
        if len(token) == 64 and all(c in "0123456789abcdefABCDEF" for c in token):
            return token.lower()
    raise FitError("VJ-E0038", "manifest %s has no SHA-256 digest" % path)


def _load_catalog_sign():
    path = os.path.join(_HERE, "catalog_sign.py")
    spec = importlib.util.spec_from_file_location("catalog_sign", path)
    if spec is None or spec.loader is None:
        raise FitError("VJ-E0041", "catalog signing tool is missing: %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_catalog_signature(catalog_path, sig_path, keys_path=None, document=None):
    """Verify the detached Ed25519 signature, or raise FitError (VJ-E0041)."""
    if not os.path.exists(keys_path or _PINNED_KEYRING):
        raise FitError("VJ-E0041", "pinned keyring %s does not exist"
                       % (keys_path or _PINNED_KEYRING))
    keyring = keys_path or _PINNED_KEYRING
    if document is None:
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                document = json.load(f)
        except OSError as e:
            raise FitError("VJ-E0037", "cannot read catalog %s: %s"
                           % (catalog_path, e.strerror or e))
        except ValueError as e:
            raise FitError("VJ-E0037", "catalog %s is not valid JSON: %s" % (catalog_path, e))
    sign_mod = _load_catalog_sign()
    try:
        envelope = sign_mod.load_signature(sig_path)
        info = sign_mod.verify_catalog(document, envelope, sign_mod.load_keyring(keyring))
    except sign_mod.SignError as e:
        raise FitError(e.code, e.message)
    info["path"] = sig_path
    info["keyring"] = keyring
    return info


def verify_catalog(catalog_path, manifest_path=None, expected=None, required=False,
                   sig_path=None, keys_path=None, document=None, auto_sig=True):
    """Verify the catalog against a detached SHA-256 manifest and signature.

    Returns a dict for machine output. Raises FitError on a mismatch, on a
    signature that does not verify, or when --require-signature was given and
    neither a manifest nor a signature was supplied. A signature file next to
    the catalog (``<catalog>.sig``) is verified automatically.
    """
    actual = sha256_file(catalog_path)
    sig = None
    cand_sig = sig_path
    if cand_sig is None and auto_sig:
        default_sig = catalog_path + ".sig"
        if os.path.exists(default_sig):
            cand_sig = default_sig
    if cand_sig is not None:
        if not os.path.exists(cand_sig):
            raise FitError("VJ-E0041", "signature %s does not exist" % cand_sig)
        sig = verify_catalog_signature(catalog_path, cand_sig, keys_path, document)
    want = (expected or "").lower() or None
    used_manifest = None
    if want is None:
        cand = manifest_path
        if cand is None:
            cand = catalog_path + ".sha256"
            if not os.path.exists(cand):
                cand = None
        if cand is not None:
            if not os.path.exists(cand):
                raise FitError("VJ-E0038", "manifest %s does not exist" % cand)
            want = read_manifest(cand, catalog_path)
            used_manifest = cand
    if want is None:
        if sig is not None:
            return {"path": catalog_path, "sha256": actual, "verified": True,
                    "manifest": None, "signature": sig,
                    "detail": "Ed25519 signature by %s (key id %s)"
                              % (sig["alg"], sig["key_id"])}
        if required:
            raise FitError(
                "VJ-E0039",
                "catalog signature required but no SHA-256 manifest or Ed25519 "
                "signature was supplied (--manifest, --sha256, --sig or %s.sig)"
                % os.path.basename(catalog_path),
            )
        return {"path": catalog_path, "sha256": actual, "verified": False,
                "manifest": None, "signature": None,
                "detail": "no manifest or signature supplied (unverified catalog)"}
    if want != actual:
        raise FitError(
            "VJ-E0038",
            "catalog SHA-256 mismatch: manifest says %s, file is %s" % (want, actual),
        )
    detail = "SHA-256 manifest matches"
    if sig is not None:
        detail += " + Ed25519 signature by %s (key id %s)" % (sig["alg"], sig["key_id"])
    return {"path": catalog_path, "sha256": actual, "verified": True,
            "manifest": used_manifest, "signature": sig, "detail": detail}


def card_key(cu, vram_bytes):
    gib = float(vram_bytes) / float(1 << 30)
    best = None
    for (c, g) in _CARD_MAP_KEYS:
        if c == int(cu):
            delta = abs(gib - g)
            if delta <= 1.5 and (best is None or delta < best[0]):
                best = (delta, _CARD_MAP[(c, g)])
    if best is not None:
        return best[1]
    raise FitError(
        "VJ-E0036",
        "unsupported card in hw profile: %d CU, %.1f GiB VRAM (known: %s)"
        % (int(cu), gib, ", ".join(plan_mod.GPUS)),
    )


def cards_from_profile(doc):
    if not isinstance(doc, dict):
        raise FitError("VJ-E0037", "hw profile is not a JSON object")
    schema = doc.get("schema")
    if schema != 1:
        raise FitError("VJ-E0026", "unsupported hw_profile schema %r (expected 1)" % (schema,))
    gpus = doc.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        raise FitError("VJ-E0028", "hw profile has no \"gpus\" array")
    cards = []
    for i, g in enumerate(gpus):
        if not isinstance(g, dict):
            raise FitError("VJ-E0028", "hw profile gpu %d is not an object" % i)
        cu = g.get("cu", g.get("n_cu"))
        vram = g.get("vram_bytes")
        if not isinstance(cu, int) or not isinstance(vram, int) or vram <= 0:
            raise FitError(
                "VJ-E0028",
                "hw profile gpu %d is missing a positive integer \"cu\" or \"vram_bytes\"" % i,
            )
        cards.append(card_key(cu, vram))
    return cards


def ram_from_profile(doc):
    """Extract optional positive host_ram_gb and host_ram_bw_gbs from hw_profile JSON."""
    if not isinstance(doc, dict):
        return None, None
    out = []
    for key in ("host_ram_gb", "host_ram_bw_gbs"):
        val = doc.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0:
            out.append(float(val))
        else:
            out.append(None)
    return out[0], out[1]


def load_catalog(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise FitError("VJ-E0037", "cannot read catalog %s: %s" % (path, e.strerror or e))
    except ValueError as e:
        raise FitError("VJ-E0037", "catalog %s is not valid JSON: %s" % (path, e))
    if not isinstance(doc, dict) or not isinstance(doc.get("models"), list):
        raise FitError("VJ-E0037", "catalog %s has no \"models\" array" % path)
    if doc.get("schema") not in (None, "vegajet-catalog/1"):
        raise FitError("VJ-E0037", "unsupported catalog schema %r" % (doc.get("schema"),))
    return doc


def register_model(entry):
    """Map a catalog entry onto the planner's model table.

    Known ids keep the solver's calibrated row. A new id is registered from
    the catalog dimensions so the same solver handles it.
    """
    mid = entry.get("id")
    if not isinstance(mid, str) or not mid:
        raise FitError("VJ-E0040", "catalog entry without a string \"id\"")
    if mid in plan_mod.MODELS:
        return mid
    need = ("display_name", "params_total_b", "params_active_b", "layers",
            "experts", "top_k", "routed_expert_fraction", "kv_kib_per_token_q8")
    missing = [k for k in need if entry.get(k) is None]
    if missing:
        raise FitError(
            "VJ-E0040",
            "catalog model '%s' is not in the planner and lacks %s" % (mid, ", ".join(missing)),
        )
    plan_mod.MODELS[mid] = (
        str(entry["display_name"]),
        float(entry["params_total_b"]),
        float(entry["params_active_b"]),
        int(entry["layers"]),
        int(entry["experts"]),
        int(entry["top_k"]),
        float(entry["routed_expert_fraction"]),
        float(entry["kv_kib_per_token_q8"]),
    )
    return mid


def _goal_score(entry, goal):
    scores = entry.get("scores") or {}
    if goal == "overall" or goal == "long-context":
        vals = []
        for k in ("coding", "reasoning", "chat"):
            v = (scores.get(k) or {}).get("value")
            if isinstance(v, (int, float)):
                vals.append(float(v))
        if not vals:
            return None, None
        chosen = sum(vals) / len(vals)
        src = "mean of " + ", ".join(
            sorted(k for k in ("coding", "reasoning", "chat")
                   if isinstance((scores.get(k) or {}).get("value"), (int, float)))
        )
        first = scores.get("coding") or scores.get("reasoning") or scores.get("chat") or {}
        meta = {"source": src, "date": first.get("date"), "kind": first.get("kind", "public")}
        return chosen, meta
    cell = scores.get(goal) or {}
    v = cell.get("value")
    if not isinstance(v, (int, float)):
        return None, cell
    return float(v), cell


def plan_candidates(model_key, cards, ram_gb, ram_bw, ctx, quality_floor):
    """Scan the solver's speed-floor frontier; one candidate per (quant, prune)."""
    seen = {}
    for sf in _SPEED_FLOORS:
        _, c, _ = plan(model_key, cards, ram_gb, ram_bw, ctx, quality_floor, sf)
        if c is not None:
            seen[(c["quant"], round(c["prune"], 4))] = c
    return list(seen.values())


def choose_candidate(cands, tok_floor):
    feasible = [c for c in cands if c["tok_s"] >= tok_floor]
    if feasible:
        return max(feasible, key=lambda c: (c["quality"], c["tok_s"])), True
    if cands:
        return max(cands, key=lambda c: (c["tok_s"], c["quality"])), False
    return None, False


def why_not_fit(model_key, cards, ram_gb, ctx, quality_floor):
    spec = plan_mod.MODELS[model_key]
    total, experts, kv_kb = spec[1], spec[4], spec[7]
    dense = int(experts) == 0
    vram, _, _ = plan_mod.rig(cards)
    kv_gb = float(kv_kb) * ctx / 1024.0 / 1024.0 * 0.53
    budget = vram - kv_gb
    cap = plan_mod.NATIVE_MAX_BPW.get(model_key, 99)
    ladder = [q for q in plan_mod.QUANTS
              if q[1] <= cap + 0.3 and q[2] >= quality_floor]
    if not ladder:
        return ("no quant reaches the %.0f%% quality floor at the source precision "
                "(cap %.2f bpw)" % (quality_floor * 100.0, cap))
    q = min(ladder, key=lambda x: x[1])
    size = float(total) * q[1] / 8.0
    if dense and size > budget:
        return ("dense weights need %.0f GB at %s but only %.1f GB VRAM is usable "
                "after %.1f GB KV; dense models cannot offload or prune"
                % (size, q[0], budget, kv_gb))
    avail = budget + ram_gb * 0.85
    if size > avail:
        return ("smallest plan (%s) needs %.0f GB but VRAM + offload budget is "
                "%.0f GB (%.1f GB VRAM after KV + %.0f GB RAM)"
                % (q[0], size, avail, budget, ram_gb * 0.85))
    return ("no plan meets the %.0f%% quality floor within the VRAM and host-RAM "
            "budget" % (quality_floor * 100.0))


def _fmt_gpus(cards):
    counts = {}
    order = []
    for c in cards:
        if c not in counts:
            counts[c] = 0
            order.append(c)
        counts[c] += 1
    parts = []
    for c in order:
        name = plan_mod.GPUS[c][0]
        isa = plan_mod.GPUS[c][4]
        parts.append("%d× %s (%s)" % (counts[c], name, isa))
    return " + ".join(parts)


def build_rows(catalog, cards, ram_gb, ram_bw, ctx, goal, tok_floor, quality_floor):
    rows = []
    for entry in catalog["models"]:
        mid = register_model(entry)
        name = plan_mod.MODELS[mid][0]
        cands = plan_candidates(mid, cards, ram_gb, ram_bw, ctx, quality_floor)
        chosen, meets = choose_candidate(cands, tok_floor)
        raw, meta = _goal_score(entry, goal)
        if chosen is None:
            rows.append({
                "id": mid, "display_name": name, "fits": False,
                "reason": why_not_fit(mid, cards, ram_gb, ctx, quality_floor),
                "meets_speed_floor": False, "plan": None,
                "score": None if raw is None else round(raw, 2),
                "score_meta": meta or {},
            })
            continue
        retention = float(chosen["quality"])
        composite = None if raw is None else raw * retention
        rows.append({
            "id": mid,
            "display_name": name,
            "fits": True,
            "reason": "",
            "meets_speed_floor": bool(meets),
            "plan": {
                "quant": chosen["quant"],
                "bpw": round(float(chosen["bpw"]), 3),
                "prune_pct": round(float(chosen["prune"]) * 100.0, 1),
                "tok_s": round(float(chosen["tok_s"]), 1),
                "speed_pct": round(float(chosen["speed"]) * 100.0, 1),
                "offload_gb": round(float(chosen["offload"]), 2),
                "vram_used_gb": round(float(chosen["vram_used"]), 2),
                "kv_gb": round(float(chosen["kv_gb"]), 2),
                "quality_retention": round(retention, 4),
            },
            "score": None if composite is None else round(composite, 2),
            "score_meta": meta or {},
        })
    rows.sort(key=lambda r: (not r["fits"], not r["meets_speed_floor"],
                             -(r["score"] if r["score"] is not None
                               else (r["plan"]["quality_retention"] * 100.0 if r["fits"] else 0.0)),
                             -(r["plan"]["tok_s"] if r["fits"] else 0.0)))
    rank = 0
    for r in rows:
        if r["fits"]:
            rank += 1
            r["rank"] = rank
        else:
            r["rank"] = None
    return rows


def render_text(cards_line, rows, goal, tok_floor, ctx, ram_gb, ram_bw, catalog_info):
    out = []
    out.append("Detected: %s · %.0f GB RAM @ ~%.0f GB/s" % (cards_line, ram_gb, ram_bw))
    out.append("Catalog : %s (%s)" % (catalog_info["path"], catalog_info["detail"]))
    out.append("Goal    : %s   speed floor %g tok/s   context %d tok" % (goal, tok_floor, ctx))
    out.append("")
    out.append("%2s  %-28s %-12s %5s %6s %6s %8s %8s" %
               ("#", "model", "plan", "prune", "tok/s", "speed", "quality", "score"))
    for r in rows:
        if not r["fits"]:
            continue
        p = r["plan"]
        label = _score_label(r)
        flag = "" if r["meets_speed_floor"] else "  !"
        out.append("%2d  %-28s %-12s %4.0f%% %6.0f %5.0f%% %7.1f%% %8s%s" %
                   (r["rank"], r["display_name"], p["quant"], p["prune_pct"],
                    p["tok_s"], p["speed_pct"], p["quality_retention"] * 100.0,
                    label, flag))
    missing = [r for r in rows if not r["fits"]]
    if missing:
        out.append("")
        out.append("Does not fit:")
        for r in missing:
            out.append("  %-28s %s" % (r["display_name"], r["reason"]))
    out.append("")
    out.append("quality = retention vs. the unquantized model (planner placeholder until vj-eval).")
    out.append("score   = catalog benchmark × retention; est = public benchmark, meas = community vj-eval.")
    return "\n".join(out)


def _score_label(r):
    if r["score"] is None:
        return "-"
    kind = "meas" if r["score_meta"].get("kind") == "measured" or r.get("_meas") else "est"
    return "%s %.0f" % (kind, r["score"])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Rank catalog models that fit the detected cards (VJ-214).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("hardware")
    src.add_argument("--profile", help="hw_profile.json (schema 1) from core/hw_profile.hpp")
    src.add_argument("--cards", help="card shorthand, e.g. mi50-32:3 or mi50-16:2,mi60:1")
    src.add_argument("--ram-gb", type=float, default=None,
                     help="host RAM in GB (default: hw_profile host_ram_gb, else 128)")
    src.add_argument("--ram-bw", type=float, default=None,
                     help="sustained host DDR GB/s (default: hw_profile host_ram_bw_gbs, else 40)")
    adv = ap.add_argument_group("advisor")
    adv.add_argument("--catalog", default=os.path.join(_ROOT, "docs", "specs", "catalog.example.json"),
                     help="catalog JSON (default: docs/specs/catalog.example.json)")
    adv.add_argument("--manifest", help="detached SHA-256 manifest (default: <catalog>.sha256 if present)")
    adv.add_argument("--sha256", help="expected catalog SHA-256 (overrides a manifest)")
    adv.add_argument("--sig", help="detached Ed25519 signature (default: <catalog>.sig if present)")
    adv.add_argument("--keys", help="pinned keyring (default: catalog/keys/pinned.json)")
    adv.add_argument("--require-signature", action="store_true",
                     help="fail when no SHA-256 manifest/digest or Ed25519 signature is supplied")
    adv.add_argument("--goal", default="coding",
                     choices=["coding", "chat", "reasoning", "long-context", "overall"])
    adv.add_argument("--ctx", type=int, default=None,
                     help="context tokens (default 32768; 131072 for --goal long-context)")
    adv.add_argument("--speed-floor", type=float, default=20.0,
                     help="interactive decode floor in tok/s (default 20; 5 = patient mode)")
    adv.add_argument("--quality", type=float, default=0.98,
                     help="minimum quality retention (default 0.98)")
    adv.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    try:
        if a.profile and a.cards:
            raise FitError("VJ-E0037", "pass --profile or --cards, not both")
        profile = None
        if a.profile:
            try:
                with open(a.profile, "r", encoding="utf-8") as f:
                    profile = json.load(f)
            except OSError as e:
                raise FitError("VJ-E0027", "cannot read hw profile %s: %s" % (a.profile, e.strerror or e))
            except ValueError as e:
                raise FitError("VJ-E0027", "hw profile %s is not valid JSON: %s" % (a.profile, e))
            cards = cards_from_profile(profile)
        else:
            cards = plan_mod.parse_gpus(a.cards or "mi50-32:3")
        if not cards:
            raise FitError("VJ-E0036", "no cards detected")
        prof_ram_gb, prof_ram_bw = ram_from_profile(profile)
        ram_gb = a.ram_gb if a.ram_gb is not None else (prof_ram_gb if prof_ram_gb is not None else 128.0)
        ram_bw = a.ram_bw if a.ram_bw is not None else (prof_ram_bw if prof_ram_bw is not None else 40.0)
        ctx = a.ctx
        if ctx is None:
            ctx = 131072 if a.goal == "long-context" else 32768
        catalog = load_catalog(a.catalog)
        info = verify_catalog(a.catalog, a.manifest, a.sha256, a.require_signature,
                              sig_path=a.sig, keys_path=a.keys, document=catalog)
        rows = build_rows(catalog, cards, ram_gb, ram_bw, ctx, a.goal,
                          a.speed_floor, a.quality)
        # Measured-ness is per catalog entry; stash it for the text renderer.
        by_id = {e["id"]: e for e in catalog["models"] if isinstance(e, dict) and e.get("id")}
        for r in rows:
            e = by_id.get(r["id"], {})
            r["_meas"] = bool(e.get("community_vj_eval"))
            r["score_meta"] = dict(r.get("score_meta") or {})
            if r["_meas"]:
                r["score_meta"]["kind"] = "measured"
        vram, bw, n = plan_mod.rig(cards)
        rig = {
            "cards": cards,
            "card_summary": _fmt_gpus(cards),
            "n_cards": n,
            "usable_vram_gb": round(vram, 2),
            "aggregate_bw_gbs": round(float(bw), 1),
            "ram_gb": ram_gb,
            "ram_bw_gbs": ram_bw,
        }
        if a.json:
            doc = {
                "schema": "vegajet-fit/1",
                "goal": a.goal,
                "context_tokens": ctx,
                "speed_floor_tok_s": a.speed_floor,
                "quality_floor": a.quality,
                "rig": rig,
                "catalog": {k: info[k] for k in ("path", "sha256", "verified", "manifest",
                                                 "signature", "detail")},
                "models": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
            }
            print(json.dumps(doc, indent=2, sort_keys=False))
        else:
            print(render_text(_fmt_gpus(cards), rows, a.goal, a.speed_floor, ctx,
                              ram_gb, ram_bw, info))
        return 0
    except FitError as e:
        print("vegajet fit: %s: %s" % (e.code, e.message), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
