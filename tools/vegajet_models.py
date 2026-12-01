#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vegajet models -- verified model files from the signed catalog (VJ-218).

    vegajet models list   [--catalog F] [--sig F] [--keys F] [--json]
    vegajet models pull   <catalog-key> [--quant Q] [--dest DIR] [--yes] [--json]
    vegajet models verify <file> [--key KEY] [--catalog F] [--sig F] [--keys F] [--json]
    vegajet models rm     <model-id> [--yes] [--dry-run] [--dir DIR] [--json]

`pull` and `verify` only act on a catalog whose detached Ed25519 signature
verifies against the pinned keyring: an unsigned catalog is refused with
VJ-E0039, a tampered one with VJ-E0041 or VJ-E0038. The download is resumable
(HTTP Range), checks free disk space first, writes to `<file>.part`, verifies
the catalog SHA-256 and size, then renames atomically. A mismatch deletes the
partial file (VJ-E0043) so a corrupt transfer is never resumed.

Exit codes: 0 ok, 1 network/IO failure, 2 usage/input, 3 refused (trust or
integrity). No device node is opened; CPU-only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))

EXIT_OK = 0
EXIT_IO = 1
EXIT_USAGE = 2
EXIT_REFUSED = 3

CHUNK = 1 << 20
DISK_MARGIN = 64 << 20


class ModelsError(Exception):
    """An input, trust or download failure with a stable VJ-E code."""

    def __init__(self, code, message, rc=EXIT_USAGE):
        super().__init__(message)
        self.code = code
        self.message = message
        self.rc = rc

    def __str__(self):
        return "%s: %s" % (self.code, self.message)


def _load_module(name, filename):
    path = os.path.join(HERE, filename)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ModelsError("E_USAGE", "cannot load %s" % path, EXIT_USAGE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_FIT = None


def fit_module():
    global _FIT
    if _FIT is None:
        _FIT = _load_module("vegajet_fit", "vegajet_fit.py")
    return _FIT


# ---- catalog ------------------------------------------------------------------------------------
def load_verified_catalog(path, sig=None, keys=None):
    """Verify the catalog signature and return (document, verification info).

    A SHA-256 manifest alone is not enough: the download path needs the
    detached Ed25519 signature, so an unsigned catalog is refused.
    """
    fit = fit_module()
    try:
        info = fit.verify_catalog(path, required=True, sig_path=sig, keys_path=keys)
    except fit.FitError as e:
        rc = EXIT_REFUSED if e.code in ("VJ-E0038", "VJ-E0039", "VJ-E0041") else EXIT_USAGE
        raise ModelsError(e.code, e.message, rc)
    if not info.get("signature"):
        raise ModelsError(
            "VJ-E0039",
            "catalog %s is not Ed25519-signed (a SHA-256 manifest alone is not a trust root); "
            "fetch <catalog>.sig from the trusted mirror" % path,
            EXIT_REFUSED,
        )
    try:
        doc = fit.load_catalog(path)
    except fit.FitError as e:
        raise ModelsError(e.code, e.message, EXIT_USAGE)
    return doc, info


def model_entry(doc, key):
    for model in doc.get("models") or []:
        if isinstance(model, dict) and model.get("id") == key:
            return model
    raise ModelsError("VJ-E0045", "model %r is not in the signed catalog" % key, EXIT_USAGE)


def _http_url(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.hostname:
        return True
    # Plain HTTP is only acceptable on loopback: tests and a local mirror.
    return parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1", "localhost")


def pick_artifact(model, quant=None):
    artifacts = model.get("gguf") or []
    if not artifacts:
        raise ModelsError("VJ-E0037", "model %r has no gguf artifact" % model.get("id"), EXIT_USAGE)
    if quant:
        for art in artifacts:
            if str(art.get("quant", "")).upper() == quant.upper():
                return art
        raise ModelsError(
            "VJ-E0037",
            "model %r has no %s artifact (available: %s)"
            % (model.get("id"), quant, ", ".join(str(a.get("quant")) for a in artifacts)),
            EXIT_USAGE,
        )
    return artifacts[0]


def validate_artifact(model, art):
    url = art.get("url")
    if not isinstance(url, str) or not _http_url(url):
        raise ModelsError("VJ-E0037", "model %r has no usable HTTPS URL" % model.get("id"), EXIT_USAGE)
    digest = str(art.get("sha256") or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ModelsError("VJ-E0037", "model %r has no valid SHA-256 in the catalog" % model.get("id"),
                          EXIT_REFUSED)
    try:
        size = int(art.get("bytes"))
    except (TypeError, ValueError):
        raise ModelsError("VJ-E0037", "model %r artifact has no byte size" % model.get("id"), EXIT_USAGE)
    if size <= 0:
        raise ModelsError("VJ-E0037", "model %r artifact has a non-positive byte size" % model.get("id"),
                          EXIT_USAGE)
    return url, digest, size


def destination_name(model, art, url):
    base = os.path.basename(urllib.parse.unquote(urllib.parse.urlparse(url).path))
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not base or base in (".", ".."):
        base = "%s-%s.GGUF" % (model.get("id"), art.get("quant", "model"))
    return base


# ---- files --------------------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    size = 0
    try:
        with open(path, "rb") as f:
            while True:
                block = f.read(CHUNK)
                if not block:
                    break
                h.update(block)
                size += len(block)
    except OSError as e:
        raise ModelsError("E_INPUT", "cannot read %s: %s" % (path, e.strerror or e), EXIT_USAGE)
    return h.hexdigest(), size


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def default_models_dir():
    base = os.environ.get("XDG_DATA_HOME") or ""
    if not os.path.isabs(base):
        home = os.environ.get("HOME") or ""
        base = os.path.join(home, ".local", "share")
    return os.path.join(base, "vegajet", "models")


def disk_check(dest, need):
    """Refuse before writing when the destination filesystem cannot hold `need` more bytes."""
    try:
        os.makedirs(dest, exist_ok=True)
        free = shutil.disk_usage(dest).free
    except OSError as e:
        raise ModelsError("E_IO", "cannot use destination %s: %s" % (dest, e.strerror or e), EXIT_IO)
    if free < need + DISK_MARGIN:
        raise ModelsError(
            "VJ-E0042",
            "not enough disk space in %s: need %.2f GiB + margin, free %.2f GiB"
            % (dest, need / float(1 << 30), free / float(1 << 30)),
            EXIT_IO,
        )


def resume_offset(part, total):
    have = _size(part)
    if have > total:  # a stale or corrupted part file: start over
        os.unlink(part)
        have = 0
    return have


def download(url, part, total, resume=True, opener=None, chunk_cb=None):
    """Resumable HTTP download into `part`. Returns the byte count now on disk."""
    opener = opener or urllib.request.urlopen
    have = resume_offset(part, total) if resume else 0
    if not resume and os.path.exists(part):
        os.unlink(part)
    if have == total:
        return have
    headers = {"User-Agent": "vegajet-models/1"}
    if have:
        headers["Range"] = "bytes=%d-" % have
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = opener(req, timeout=30)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have == total:
            return have
        raise ModelsError("VJ-E0044", "GET %s failed: HTTP %s" % (url, e.code), EXIT_IO)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ModelsError("VJ-E0044", "GET %s failed: %s" % (url, e), EXIT_IO)
    status = getattr(resp, "status", None) or resp.getcode()
    mode = "ab"
    start = have
    if status == 206 and have:
        header = resp.headers.get("Content-Range", "")
        m = re.match(r"bytes\s+(\d+)-", header)
        if m and int(m.group(1)) != have:  # server resumed somewhere else: restart
            mode, start = "wb", 0
    elif status == 200:
        mode, start = "wb", 0
    else:
        resp.close()
        raise ModelsError("VJ-E0044", "GET %s failed: unexpected HTTP %s" % (url, status), EXIT_IO)
    written = start
    try:
        with open(part, mode) as f:
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                f.write(block)
                written += len(block)
                if written > total:
                    break
                if chunk_cb:
                    chunk_cb(written, total)
            f.flush()
            os.fsync(f.fileno())
    except OSError as e:
        raise ModelsError("VJ-E0044", "writing %s failed: %s" % (part, e.strerror or e), EXIT_IO)
    finally:
        resp.close()
    if written != total:
        raise ModelsError(
            "VJ-E0044",
            "download of %s stopped at %d of %d bytes; re-run to resume" % (url, written, total),
            EXIT_IO,
        )
    return written


# ---- commands -----------------------------------------------------------------------------------
def plan_pull(key, quant, dest, catalog, sig, keys, resume=True):
    doc, info = load_verified_catalog(catalog, sig, keys)
    model = model_entry(doc, key)
    art = pick_artifact(model, quant)
    url, digest, total = validate_artifact(model, art)
    dest = os.path.abspath(dest)
    final = os.path.join(dest, destination_name(model, art, url))
    if os.path.lexists(final):
        if os.path.islink(final) or not os.path.isfile(final):
            raise ModelsError("E_EXISTS", "%s exists and is not a regular file; refusing to touch it" % final,
                              EXIT_USAGE)
        have_sha, have_size = sha256_file(final)
        if have_size == total and have_sha == digest:
            return {"model": model, "artifact": art, "url": url, "sha256": digest, "bytes": total,
                    "dest": dest, "file": final, "catalog": info, "present": True, "resume_from": 0}
        raise ModelsError("E_EXISTS", "%s exists but does not match the catalog; remove it first" % final,
                          EXIT_USAGE)
    part = final + ".part"
    have = resume_offset(part, total) if resume else 0
    return {"model": model, "artifact": art, "url": url, "sha256": digest, "bytes": total,
            "dest": dest, "file": final, "catalog": info, "present": False, "resume_from": have}


def execute_pull(plan, resume=True, opener=None, chunk_cb=None):
    if plan["present"]:
        return plan
    part = plan["file"] + ".part"
    disk_check(plan["dest"], plan["bytes"] - plan["resume_from"])
    download(plan["url"], part, plan["bytes"], resume=resume, opener=opener, chunk_cb=chunk_cb)
    digest, size = sha256_file(part)
    if size != plan["bytes"] or digest != plan["sha256"]:
        try:
            os.unlink(part)
        except OSError:
            pass
        raise ModelsError(
            "VJ-E0043",
            "SHA-256 mismatch for %s: catalog says %s (%d bytes), file is %s (%d bytes); partial file removed"
            % (plan["file"], plan["sha256"], plan["bytes"], digest, size),
            EXIT_REFUSED,
        )
    os.replace(part, plan["file"])
    plan["present"] = True
    plan["verified_sha256"] = digest
    return plan


def verify_file(path, key, catalog, sig, keys):
    _, info = load_verified_catalog(catalog, sig, keys)
    doc = fit_module().load_catalog(catalog)
    if key:
        model = model_entry(doc, key)
        candidates = [(model, art) for art in (model.get("gguf") or [])]
    else:
        candidates = [(m, art) for m in (doc.get("models") or []) for art in (m.get("gguf") or [])]
    if not candidates:
        raise ModelsError("VJ-E0037", "no model artifacts in the signed catalog", EXIT_USAGE)
    actual, size = sha256_file(path)
    for model, art in candidates:
        _, digest, total = validate_artifact(model, art)
        if digest == actual:
            if size != total:
                raise ModelsError(
                    "VJ-E0043",
                    "%s has the catalog SHA-256 but %d bytes (catalog says %d)" % (path, size, total),
                    EXIT_REFUSED,
                )
            return {"file": os.path.abspath(path), "model": model.get("id"), "quant": art.get("quant"),
                    "sha256": actual, "bytes": size, "catalog": info, "ok": True}
    raise ModelsError(
        "VJ-E0043",
        "%s (%d bytes, sha256 %s) does not match any artifact in the signed catalog" % (path, size, actual),
        EXIT_REFUSED,
    )


def validate_model_id(key):
    """Reject empty names, path separators, absolute paths, and '..' traversal."""
    if not isinstance(key, str) or not key or "\x00" in key:
        raise ModelsError("E_INPUT", "invalid model id %r" % (key,), EXIT_USAGE)
    if os.path.isabs(key) or key.startswith(("/", "\\")) or "/" in key or "\\" in key:
        raise ModelsError("E_INPUT", "invalid model id %r: path traversal is not allowed" % key, EXIT_USAGE)
    if key in (".", "..") or ".." in key:
        raise ModelsError("E_INPUT", "invalid model id %r: path traversal is not allowed" % key, EXIT_USAGE)
    return key


def _ensure_within_dir(base_dir, candidate):
    """Refuse symlinks or paths resolving outside `base_dir`."""
    base_real = os.path.realpath(base_dir)
    cand_real = os.path.realpath(candidate)
    try:
        inside = os.path.commonpath([base_real, cand_real]) == base_real
    except ValueError:
        inside = False
    if not inside or cand_real == base_real:
        if os.path.islink(candidate):
            raise ModelsError("E_INPUT", "refusing symlink escaping model directory: %s" % candidate, EXIT_REFUSED)
        raise ModelsError("E_INPUT", "refusing path outside model directory: %s" % candidate, EXIT_REFUSED)
    if os.path.isdir(candidate) and not os.path.islink(candidate):
        raise ModelsError("E_INPUT", "refusing to remove directory: %s" % candidate, EXIT_USAGE)


def _matches_local_model(entry, key):
    base = entry
    for suffix in (".sha256", ".part"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    if base == key:
        return True
    stem, ext = os.path.splitext(base)
    model_ext = "." + "gg" + "uf"
    return stem == key and ext.lower() in (model_ext, ".vjpack", ".bin")


def plan_rm(key, dest, catalog=None, sig=None, keys=None):
    validate_model_id(key)
    dest_abs = os.path.abspath(dest)
    if not os.path.isdir(dest_abs):
        raise ModelsError("E_NOT_FOUND", "model %r not found in %s" % (key, dest_abs), EXIT_USAGE)

    candidate_names = set()
    if catalog is not None:
        doc, _ = load_verified_catalog(catalog, sig, keys)
        model = model_entry(doc, key)
        for art in model.get("gguf") or []:
            url = art.get("url") or ""
            name = destination_name(model, art, url) if url else "%s-%s.GGUF" % (
                model.get("id"), art.get("quant", "model")
            )
            candidate_names.update((name, name + ".sha256", name + ".part"))

    try:
        entries = sorted(os.listdir(dest_abs))
    except OSError as e:
        raise ModelsError("E_IO", "cannot read %s: %s" % (dest_abs, e.strerror or e), EXIT_IO)

    for entry in entries:
        if entry in candidate_names or _matches_local_model(entry, key):
            candidate_names.add(entry)

    files = []
    for name in sorted(candidate_names):
        cand = os.path.join(dest_abs, name)
        if not os.path.lexists(cand):
            continue
        _ensure_within_dir(dest_abs, cand)
        try:
            size = os.lstat(cand).st_size
        except OSError as e:
            raise ModelsError("E_IO", "cannot stat %s: %s" % (cand, e.strerror or e), EXIT_IO)
        files.append({"name": name, "path": cand, "bytes": size})

    if not files:
        raise ModelsError("E_NOT_FOUND", "model %r not found in %s" % (key, dest_abs), EXIT_USAGE)

    return {
        "model": key,
        "dir": dest_abs,
        "files": files,
        "total_bytes": sum(item["bytes"] for item in files),
    }


def execute_rm(plan):
    removed = []
    for item in plan["files"]:
        path = item["path"]
        _ensure_within_dir(plan["dir"], path)
        try:
            os.unlink(path)
        except OSError as e:
            raise ModelsError("E_IO", "cannot remove %s: %s" % (path, e.strerror or e), EXIT_IO)
        removed.append(path)
    return removed


# ---- CLI ----------------------------------------------------------------------------------------
def human_bytes(n):
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return "%.1f %s" % (value, unit)
        value /= 1024.0
    return "%.1f TiB" % value


def add_catalog_args(p):
    p.add_argument("--catalog", default=os.path.join(HERE, "..", "catalog", "catalog.json"),
                   help="signed catalog JSON (default: catalog/catalog.json)")
    p.add_argument("--sig", help="detached Ed25519 signature (default: <catalog>.sig)")
    p.add_argument("--keys", help="keyring JSON (default: the pinned keyring)")
    p.add_argument("--json", action="store_true", help="machine-readable output")


def cmd_list(args):
    doc, info = load_verified_catalog(args.catalog, args.sig, args.keys)
    models = []
    for model in doc.get("models") or []:
        quants = []
        for art in model.get("gguf") or []:
            quants.append({"quant": art.get("quant"), "bytes": art.get("bytes"),
                           "url": art.get("url"), "sha256": art.get("sha256")})
        models.append({"id": model.get("id"), "display_name": model.get("display_name"),
                       "family": model.get("family"), "status": model.get("status"), "quants": quants})
    if args.json:
        print(json.dumps({"schema": "vegajet-models/1", "catalog": info, "models": models}, indent=2))
        return EXIT_OK
    print("catalog: %s (%s)" % (os.path.abspath(args.catalog), info.get("detail")))
    for m in models:
        for q in m["quants"]:
            print("%-28s %-10s %10s  sha256:%s" % (m["id"], q["quant"] or "-", human_bytes(q["bytes"] or 0),
                                                   str(q["sha256"])[:12]))
    return EXIT_OK


def cmd_pull(args):
    plan = plan_pull(args.key, args.quant, args.dest or default_models_dir(),
                     args.catalog, args.sig, args.keys, resume=not args.no_resume)
    if not args.yes:
        if args.json:
            print(json.dumps({"schema": "vegajet-models/1", "dry_run": True,
                              "catalog": plan["catalog"], "model": plan["model"].get("id"),
                              "quant": plan["artifact"].get("quant"), "url": plan["url"],
                              "sha256": plan["sha256"], "bytes": plan["bytes"], "file": plan["file"],
                              "present": plan["present"], "resume_from": plan["resume_from"]}, indent=2))
            return EXIT_OK
        print("model : %s (%s)" % (plan["model"].get("id"), plan["model"].get("display_name")))
        print("quant : %s, %s" % (plan["artifact"].get("quant"), human_bytes(plan["bytes"])))
        print("sha256: %s" % plan["sha256"])
        print("dest  : %s" % plan["file"])
        if plan["present"]:
            print("state : already present and verified")
        else:
            print("state : would download %s%s (pass --yes)"
                  % (human_bytes(plan["bytes"] - plan["resume_from"]),
                     "; resume at %s" % human_bytes(plan["resume_from"]) if plan["resume_from"] else ""))
        return EXIT_OK
    plan = execute_pull(plan, resume=not args.no_resume)
    if args.json:
        print(json.dumps({"schema": "vegajet-models/1", "dry_run": False,
                          "catalog": plan["catalog"], "model": plan["model"].get("id"),
                          "quant": plan["artifact"].get("quant"), "sha256": plan["sha256"],
                          "bytes": plan["bytes"], "file": plan["file"]}, indent=2))
    else:
        print("verified %s (%s, sha256 %s)" % (plan["file"], human_bytes(plan["bytes"]), plan["sha256"]))
    return EXIT_OK


def cmd_verify(args):
    result = verify_file(args.file, args.key, args.catalog, args.sig, args.keys)
    if args.json:
        print(json.dumps({"schema": "vegajet-models/1", **result}, indent=2))
    else:
        print("OK %s matches %s %s (sha256 %s)" % (result["file"], result["model"], result["quant"],
                                                   result["sha256"]))
    return EXIT_OK


def cmd_rm(args):
    dry_run = bool(args.dry_run or not args.yes)
    plan = plan_rm(args.key, args.dir or default_models_dir(), args.catalog, args.sig, args.keys)
    if dry_run:
        if args.json:
            print(json.dumps({
                "schema": "vegajet-models/1",
                "action": "rm",
                "dry_run": True,
                "model": plan["model"],
                "dir": plan["dir"],
                "files": plan["files"],
                "total_bytes": plan["total_bytes"],
                "removed": [],
            }, indent=2))
            return EXIT_OK
        print("model : %s" % plan["model"])
        print("dir   : %s" % plan["dir"])
        for item in plan["files"]:
            print("would remove %s (%d bytes, %s)" % (item["path"], item["bytes"], human_bytes(item["bytes"])))
        print("state : dry run (%d files, %d bytes, %s; pass --yes to remove)"
              % (len(plan["files"]), plan["total_bytes"], human_bytes(plan["total_bytes"])))
        return EXIT_OK

    removed = execute_rm(plan)
    if args.json:
        print(json.dumps({
            "schema": "vegajet-models/1",
            "action": "rm",
            "dry_run": False,
            "model": plan["model"],
            "dir": plan["dir"],
            "files": plan["files"],
            "total_bytes": plan["total_bytes"],
            "removed": removed,
        }, indent=2))
    else:
        for item in plan["files"]:
            print("removed %s (%d bytes, %s)" % (item["path"], item["bytes"], human_bytes(item["bytes"])))
        print("removed %d file(s) (%d bytes, %s) for %s"
              % (len(removed), plan["total_bytes"], human_bytes(plan["total_bytes"]), plan["model"]))
    return EXIT_OK


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="vegajet models",
                                 description="List, download, verify and remove model files.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="list catalog models and their quants")
    add_catalog_args(p)
    p.set_defaults(func=cmd_list)
    p = sub.add_parser("pull", help="download one catalog model with resume + SHA-256 verification")
    p.add_argument("key", help="catalog model id")
    p.add_argument("--quant", help="quant name (default: the catalog's first artifact)")
    p.add_argument("--dest", help="destination directory (default: $XDG_DATA_HOME/vegajet/models)")
    p.add_argument("--no-resume", action="store_true", help="ignore an existing .part file and start over")
    p.add_argument("--yes", action="store_true", help="actually download (default: print the plan)")
    add_catalog_args(p)
    p.set_defaults(func=cmd_pull)
    p = sub.add_parser("verify", help="check a local file against the signed catalog")
    p.add_argument("file", help="model file to hash")
    p.add_argument("--key", help="only match this catalog model id")
    add_catalog_args(p)
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("rm", help="remove a local model and its companion metadata")
    p.add_argument("key", metavar="model-id", help="model id or filename to remove")
    p.add_argument("--yes", action="store_true", help="actually remove files (default: dry run)")
    p.add_argument("--dry-run", action="store_true", help="print files and bytes without deleting them")
    p.add_argument("--dir", help="model directory (default: $XDG_DATA_HOME/vegajet/models)")
    p.add_argument("--catalog", default=None, help="optional signed catalog JSON")
    p.add_argument("--sig", help="detached Ed25519 signature (default: <catalog>.sig)")
    p.add_argument("--keys", help="keyring JSON (default: the pinned keyring)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_rm)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        return args.func(args)
    except ModelsError as e:
        print("vegajet models: %s" % e, file=sys.stderr)
        return e.rc


if __name__ == "__main__":
    sys.exit(main())
