#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Catalog signing and verification (VJ-214) -- Ed25519, stdlib only.

The model catalog is a JSON document signed with a detached Ed25519
signature. The signature covers the *canonical* JSON bytes of the document
(``json.dumps`` with sorted keys, ``","``/``":"`` separators, UTF-8), so a
mirror may re-indent the file but cannot change a single value. The detached
``.sig`` file is a small JSON envelope that names the signing key id; the
client holds a pinned keyring and rejects any key id it does not know, which
is how key rotation works without shipping a new binary.

Ed25519 is implemented here in pure Python following RFC 8032 (about 100
lines of group arithmetic over ``hashlib.sha512``) because the repository
does not depend on the ``cryptography`` package. The implementation is not
constant-time; use it for signing inside a trusted CI job and for verifying
public data, not inside a server that faces chosen-message timing attacks.

Commands
  python3 tools/catalog_sign.py keygen --key-id vj-catalog-2026-01 \\
      --out catalog.key.json --keyring-out catalog.keys.json
  python3 tools/catalog_sign.py sign --catalog catalog.json \\
      --key catalog.key.json --out catalog.json.sig
  python3 tools/catalog_sign.py verify --catalog catalog.json \\
      --sig catalog.json.sig --keyring catalog/keys/pinned.json --json
  python3 tools/catalog_sign.py canonical --catalog catalog.json
  python3 tools/catalog_sign.py pubkey --key catalog.key.json

Exit codes: 0 success, 2 a verification or input failure (the ``VJ-E`` code
is printed). A private key is never written by anything but ``keygen`` and
never belongs in the repository; CI passes it through the
``CATALOG_SIGNING_KEY`` secret.
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

SIG_SCHEMA = "vegajet-signature/1"
KEY_SCHEMA = "vegajet-signing-key/1"
KEYRING_SCHEMA = "vegajet-catalog-keys/1"
ALG = "ed25519"

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_I = pow(2, (_P - 1) // 4, _P)
_BASE_ENCODED = bytes.fromhex("58" + "66" * 31)


class SignError(Exception):
    """A signing/verification failure with a stable catalogue code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------
# Ed25519 (RFC 8032 section 5.1) in extended twisted Edwards coordinates.
# --------------------------------------------------------------------------
def _point_add(p, q):
    a = (p[1] - p[0]) * (q[1] - q[0]) % _P
    b = (p[1] + p[0]) * (q[1] + q[0]) % _P
    c = 2 * p[3] * q[3] * _D % _P
    d = 2 * p[2] * q[2] % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _point_mul(scalar, point):
    result = (0, 1, 1, 0)
    while scalar > 0:
        if scalar & 1:
            result = _point_add(result, point)
        point = _point_add(point, point)
        scalar >>= 1
    return result


def _point_compress(point):
    zinv = pow(point[2], _P - 2, _P)
    x = point[0] * zinv % _P
    y = point[1] * zinv % _P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _point_decompress(encoded):
    if len(encoded) != 32:
        raise ValueError("point encoding must be 32 bytes")
    value = int.from_bytes(encoded, "little")
    sign = value >> 255
    y = value & ((1 << 255) - 1)
    if y >= _P:
        raise ValueError("non-canonical point encoding")
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = x * _I % _P
    if (x * x - xx) % _P != 0:
        raise ValueError("point is not on the curve")
    if (x & 1) != sign:
        x = _P - x
    return (x, y, 1, x * y % _P)


def _expand_seed(seed):
    if len(seed) != 32:
        raise SignError("VJ-E0037", "an Ed25519 seed must be exactly 32 bytes")
    digest = hashlib.sha512(seed).digest()
    scalar = int.from_bytes(digest[:32], "little")
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    return scalar, digest[32:]


def _hash_mod_l(data):
    return int.from_bytes(hashlib.sha512(data).digest(), "little") % _L


def public_key_from_seed(seed):
    """Return the 32-byte public key for a 32-byte Ed25519 seed."""
    scalar, _ = _expand_seed(seed)
    return _point_compress(_point_mul(scalar, _point_decompress(_BASE_ENCODED)))


def sign(message, seed):
    """Return the 64-byte RFC 8032 signature of ``message`` under ``seed``."""
    if not isinstance(message, (bytes, bytearray)):
        raise SignError("VJ-E0037", "the signed message must be bytes")
    scalar, prefix = _expand_seed(seed)
    public = _point_compress(_point_mul(scalar, _point_decompress(_BASE_ENCODED)))
    nonce = _hash_mod_l(prefix + bytes(message))
    encoded_r = _point_compress(_point_mul(nonce, _point_decompress(_BASE_ENCODED)))
    challenge = _hash_mod_l(encoded_r + public + bytes(message))
    s = (nonce + challenge * scalar) % _L
    return encoded_r + int.to_bytes(s, 32, "little")


def verify(message, signature, public_key):
    """True when ``signature`` is a valid RFC 8032 signature of ``message``."""
    try:
        signature = bytes(signature)
        public_key = bytes(public_key)
    except TypeError:
        return False
    if len(signature) != 64 or len(public_key) != 32:
        return False
    encoded_r = signature[:32]
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    try:
        point_a = _point_decompress(public_key)
        point_r = _point_decompress(encoded_r)
    except ValueError:
        return False
    challenge = _hash_mod_l(encoded_r + public_key + bytes(message))
    left = _point_compress(_point_mul(s, _point_decompress(_BASE_ENCODED)))
    right = _point_compress(_point_add(point_r, _point_mul(challenge, point_a)))
    return left == right


# --------------------------------------------------------------------------
# Canonical form and file formats
# --------------------------------------------------------------------------
def canonical_json_bytes(document):
    """Canonical bytes of a JSON document: sorted keys, no whitespace, UTF-8.

    Numbers keep their shortest round-trip representation (CPython's ``repr``
    for floats), which matches C++ ``std::to_chars``/Ryu output; the catalog
    itself should still prefer integers and strings.
    """
    try:
        text = json.dumps(document, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SignError("VJ-E0037", "catalog cannot be canonicalised: %s" % exc)
    return text.encode("utf-8")


def catalog_digest(document):
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


def _read_json(path, what):
    try:
        if path == "-":
            text = sys.stdin.read()
        else:
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read()
    except OSError as exc:
        raise SignError("VJ-E0037", "cannot read %s %s: %s" % (what, path, exc.strerror or exc))
    try:
        return json.loads(text)
    except ValueError as exc:
        raise SignError("VJ-E0037", "%s %s is not valid JSON: %s" % (what, path, exc))


def _seed_from_key_document(document, path):
    if not isinstance(document, dict):
        raise SignError("VJ-E0037", "key file %s is not a JSON object" % path)
    if document.get("schema") not in (None, KEY_SCHEMA):
        raise SignError("VJ-E0037", "key file %s has schema %r (expected %s)"
                        % (path, document.get("schema"), KEY_SCHEMA))
    if document.get("alg") not in (None, ALG):
        raise SignError("VJ-E0037", "key file %s is not an Ed25519 key" % path)
    seed_hex = document.get("seed")
    if not isinstance(seed_hex, str) or len(seed_hex) != 64:
        raise SignError("VJ-E0037", "key file %s has no 32-byte hex \"seed\"" % path)
    try:
        return bytes.fromhex(seed_hex)
    except ValueError:
        raise SignError("VJ-E0037", "key file %s has a non-hex \"seed\"" % path)


def load_signing_key(path):
    """Return (key_id, seed) from a private key file (or stdin with '-')."""
    document = _read_json(path, "key file")
    key_id = document.get("key_id")
    if not isinstance(key_id, str) or not key_id:
        raise SignError("VJ-E0037", "key file %s has no \"key_id\"" % path)
    return key_id, _seed_from_key_document(document, path)


def load_keyring(path):
    """Return {key_id: {"public_key": bytes, "placeholder": bool}, ...}."""
    document = _read_json(path, "keyring")
    if not isinstance(document, dict):
        raise SignError("VJ-E0037", "keyring %s is not a JSON object" % path)
    if document.get("schema") != KEYRING_SCHEMA:
        raise SignError("VJ-E0037", "keyring %s has schema %r (expected %s)"
                        % (path, document.get("schema"), KEYRING_SCHEMA))
    keys = document.get("keys")
    if not isinstance(keys, list) or not keys:
        raise SignError("VJ-E0037", "keyring %s has no \"keys\" array" % path)
    ring = {}
    for entry in keys:
        if not isinstance(entry, dict):
            raise SignError("VJ-E0037", "keyring %s has a non-object key" % path)
        key_id = entry.get("key_id")
        if not isinstance(key_id, str) or not key_id:
            raise SignError("VJ-E0037", "keyring %s has a key without \"key_id\"" % path)
        if entry.get("alg", ALG) != ALG:
            raise SignError("VJ-E0037", "keyring key '%s' is not Ed25519" % key_id)
        if key_id in ring:
            raise SignError("VJ-E0037", "keyring %s lists key id '%s' twice" % (path, key_id))
        hex_key = entry.get("public_key")
        if not isinstance(hex_key, str) or len(hex_key) != 64:
            raise SignError("VJ-E0037", "keyring key '%s' has no 32-byte hex "
                                        "\"public_key\"" % key_id)
        try:
            ring[key_id] = {"public_key": bytes.fromhex(hex_key),
                            "placeholder": bool(entry.get("placeholder"))}
        except ValueError:
            raise SignError("VJ-E0037", "keyring key '%s' has a non-hex "
                                        "\"public_key\"" % key_id)
    return ring


def load_signature(path):
    """Read a detached signature envelope from a file (or stdin with '-')."""
    return _read_json(path, "signature")


def keyring_entry(seed, key_id, placeholder=False, not_before=None):
    entry = {"key_id": key_id, "alg": ALG,
             "public_key": public_key_from_seed(seed).hex()}
    if not_before:
        entry["not_before"] = not_before
    if placeholder:
        entry["placeholder"] = True
    return entry


def sign_catalog(document, seed, key_id, signed_at=None):
    """Return the detached signature envelope for a catalog document."""
    body = canonical_json_bytes(document)
    signed_at = signed_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "schema": SIG_SCHEMA,
        "alg": ALG,
        "key_id": key_id,
        "signed_at": signed_at,
        "catalog_sha256": hashlib.sha256(body).hexdigest(),
        "signature": sign(body, seed).hex(),
    }


def verify_catalog(document, envelope, keyring):
    """Verify a signature envelope against a catalog document and keyring.

    Returns a small info dict; raises SignError("VJ-E0041") on any failure so
    the caller refuses the catalog.
    """
    if not isinstance(envelope, dict):
        raise SignError("VJ-E0041", "signature file is not a JSON object")
    if envelope.get("schema") != SIG_SCHEMA:
        raise SignError("VJ-E0041", "signature schema is %r (expected %s)"
                        % (envelope.get("schema"), SIG_SCHEMA))
    if envelope.get("alg") != ALG:
        raise SignError("VJ-E0041", "signature algorithm is %r (only %s is accepted)"
                        % (envelope.get("alg"), ALG))
    key_id = envelope.get("key_id")
    if not isinstance(key_id, str) or not key_id:
        raise SignError("VJ-E0041", "signature file names no key id")
    if key_id not in keyring:
        raise SignError("VJ-E0041", "signing key '%s' is not pinned in the keyring "
                                    "(pinned: %s)" % (key_id, ", ".join(sorted(keyring))))
    pinned = keyring[key_id]
    if pinned.get("placeholder"):
        raise SignError("VJ-E0041", "signing key '%s' is still the placeholder entry; "
                                    "pin the real public key before trusting the catalog"
                        % key_id)
    declared = document.get("key_id") if isinstance(document, dict) else None
    if declared is not None and declared != key_id:
        raise SignError("VJ-E0041", "catalog declares key id '%s' but is signed by '%s'"
                        % (declared, key_id))
    body = canonical_json_bytes(document)
    digest = hashlib.sha256(body).hexdigest()
    claimed = envelope.get("catalog_sha256")
    if claimed is not None and str(claimed).lower() != digest:
        raise SignError("VJ-E0041", "signature covers a different catalog: envelope says "
                                    "%s, canonical bytes are %s" % (claimed, digest))
    signature_hex = envelope.get("signature")
    if not isinstance(signature_hex, str) or len(signature_hex) != 128:
        raise SignError("VJ-E0041", "signature is not 64 bytes of hex")
    try:
        signature = bytes.fromhex(signature_hex)
    except ValueError:
        raise SignError("VJ-E0041", "signature is not valid hex")
    if not verify(body, signature, pinned["public_key"]):
        raise SignError("VJ-E0041", "Ed25519 signature does not match the catalog bytes")
    return {"schema": SIG_SCHEMA, "alg": ALG, "key_id": key_id,
            "catalog_sha256": digest, "signed_at": envelope.get("signed_at"),
            "verified": True}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _cmd_keygen(args):
    if os.path.exists(args.out) and not args.force:
        raise SignError("VJ-E0037", "%s exists; pass --force to overwrite" % args.out)
    seed = os.urandom(32)
    document = {"schema": KEY_SCHEMA, "alg": ALG, "key_id": args.key_id,
                "seed": seed.hex()}
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(args.out, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2)
        handle.write("\n")
    entry = keyring_entry(seed, args.key_id)
    if args.keyring_out:
        ring = {"schema": KEYRING_SCHEMA, "keys": [entry]}
        with open(args.keyring_out, "w", encoding="utf-8") as handle:
            json.dump(ring, handle, indent=2)
            handle.write("\n")
    print(json.dumps(entry, indent=2))
    print("private key written to %s (mode 0600); never commit it" % args.out,
          file=sys.stderr)
    return 0


def _cmd_sign(args):
    key_id, seed = load_signing_key(args.key)
    document = _read_json(args.catalog, "catalog")
    envelope = sign_catalog(document, seed, key_id, signed_at=args.signed_at)
    text = json.dumps(envelope, indent=2) + "\n"
    if args.out in (None, "-"):
        sys.stdout.write(text)
    else:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text)
    return 0


def _cmd_verify(args):
    document = _read_json(args.catalog, "catalog")
    envelope = _read_json(args.sig, "signature")
    ring = load_keyring(args.keyring)
    info = verify_catalog(document, envelope, ring)
    if args.json:
        print(json.dumps({"catalog": args.catalog, "signature": args.sig,
                          "keyring": args.keyring, "result": info}, indent=2))
    else:
        print("%s: signed by %s (key id %s, signed %s)"
              % (args.catalog, info["alg"], info["key_id"], info["signed_at"]))
    return 0


def _cmd_canonical(args):
    document = _read_json(args.catalog, "catalog")
    body = canonical_json_bytes(document)
    digest = hashlib.sha256(body).hexdigest()
    if args.out:
        with open(args.out, "wb") as handle:
            handle.write(body)
    print(digest)
    return 0


def _cmd_pubkey(args):
    key_id, seed = load_signing_key(args.key)
    print(json.dumps(keyring_entry(seed, key_id), indent=2))
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Sign and verify the VegaJet model catalog (VJ-214).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("keygen", help="create an Ed25519 signing key (tooling only)")
    gen.add_argument("--key-id", required=True)
    gen.add_argument("--out", required=True, help="private key file (mode 0600)")
    gen.add_argument("--keyring-out", help="write a keyring with the public key")
    gen.add_argument("--force", action="store_true")

    sig = sub.add_parser("sign", help="write a detached signature for a catalog")
    sig.add_argument("--catalog", required=True)
    sig.add_argument("--key", required=True, help="private key file, or - for stdin")
    sig.add_argument("--out", default="-", help="signature file (default stdout)")
    sig.add_argument("--signed-at", help="ISO-8601 timestamp (default: now, UTC)")

    ver = sub.add_parser("verify", help="verify a detached signature")
    ver.add_argument("--catalog", required=True)
    ver.add_argument("--sig", required=True)
    ver.add_argument("--keyring", required=True)
    ver.add_argument("--json", action="store_true")

    can = sub.add_parser("canonical", help="print the canonical catalog digest")
    can.add_argument("--catalog", required=True)
    can.add_argument("--out", help="also write the canonical bytes here")

    pub = sub.add_parser("pubkey", help="print the keyring entry for a private key")
    pub.add_argument("--key", required=True, help="private key file, or - for stdin")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    handlers = {"keygen": _cmd_keygen, "sign": _cmd_sign, "verify": _cmd_verify,
                "canonical": _cmd_canonical, "pubkey": _cmd_pubkey}
    try:
        return handlers[args.command](args)
    except SignError as exc:
        print("vegajet catalog-sign: %s: %s" % (exc.code, exc.message), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
