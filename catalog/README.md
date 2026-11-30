# Model catalog — signing, keys and update flow (VJ-214)

The Advisor (`vegajet fit`, `docs/specs/MODEL_ADVISOR.md`) ranks models from a
JSON catalog that is published from a separate repository (`vegajet-catalog`).
A compromised mirror must not be able to point the client at malicious files,
so the published catalog is signed with Ed25519 and the client ships a pinned
public key. This directory holds everything that is checked in: the schema, the
pinned keyring, the discovery families and the two publishing tools.

```
catalog/
  schema.json        JSON Schema for catalog.json (vegajet-catalog/1)
  families.json      orgs / families the hourly discovery job tracks
  keys/pinned.json   pinned Ed25519 public keys (placeholder until release)
  tools/discover.py  hourly job: Hugging Face API -> candidates.json
  tools/scores.py    daily job: score feed -> catalog.json
```

The signing tool is `tools/catalog_sign.py` (Ed25519, pure Python per
RFC 8032, no new dependency). The client hook is in `tools/vegajet_fit.py`.

## Trust chain

1. The publishing job runs `catalog/tools/discover.py` (hourly) and
   `catalog/tools/scores.py` (daily) inside the catalog checkout, then signs the
   result with the key from the `CATALOG_SIGNING_KEY` repository secret:
   ```sh
   python3 tools/catalog_sign.py sign --catalog catalog.json \
       --key - --out catalog.json.sig        # key JSON on stdin, never on disk
   ```
2. The PR to the catalog repository contains `catalog.json` and
   `catalog.json.sig`. Review is a bot pass plus one human (licence allow-list,
   IR support, GGUF sanity, pinned URLs).
3. A client fetches both files and verifies:
   ```sh
   python3 tools/catalog_sign.py verify --catalog catalog.json \
       --sig catalog.json.sig --keyring catalog/keys/pinned.json
   vegajet fit --catalog catalog.json --sig catalog.json.sig   # refuses on failure
   ```
   `vegajet fit` also picks up `catalog.json.sig` automatically when it sits
   next to the catalog, so the fail-closed path is the default.

### Canonical bytes

The signature covers `json.dumps(doc, sort_keys=True, separators=(",", ":"),
ensure_ascii=False)` encoded as UTF-8 — no whitespace, keys sorted by code
point, integers and floats in shortest round-trip form (CPython `repr` for
floats, the same shortest-form Ryu output as C++ `std::to_chars`). A mirror may
re-indent or re-order the file and the signature still verifies; it cannot
change a value. A client that cannot reproduce the canonical form can verify
the exact bytes it downloaded instead, which is why `canonical --out` exists:

```sh
python3 tools/catalog_sign.py canonical --catalog catalog.json --out catalog.canonical.json
```

### Detached signature file

```json
{
  "schema": "vegajet-signature/1",
  "alg": "ed25519",
  "key_id": "vj-catalog-2026-01",
  "signed_at": "2026-11-30T03:00:00Z",
  "catalog_sha256": "<sha256 of the canonical bytes>",
  "signature": "<128 hex chars>"
}
```

`key_id` and `catalog_sha256` are informational for the operator; the verifier
recomputes both, rejects a catalog whose own `key_id` disagrees with the
envelope, and rejects any key id that is not pinned.

## Key generation and rotation

The private key is generated **offline**, on a machine that is not this repo,
and never committed:

```sh
python3 tools/catalog_sign.py keygen --key-id vj-catalog-2026-01 \
    --out /secure/catalog.key.json --keyring-out /secure/catalog.pub.json
python3 tools/catalog_sign.py pubkey --key /secure/catalog.key.json   # keyring entry
```

Paste the `public_key` value into `keys/pinned.json`, drop `"placeholder": true`
and replace the `note`. Then store the key JSON in the `CATALOG_SIGNING_KEY`
repository secret (Settings → Secrets → Actions) on the catalog repository and
delete the local copy.

Rotation: generate the new key, add its id to `keys/pinned.json` **in a client
release**, then start signing with the new id — old clients reject the new
catalogs (they do not know the id), new clients accept both until the old entry
is removed. Never reuse a key id for a different key: `load_keyring` treats a
repeated id as an error. Revoking a key means deleting it from
`keys/pinned.json`; a catalog signed with a revoked id then fails closed.

While `keys/pinned.json` still carries `"placeholder": true` any signature is
rejected on purpose (VJ-E0041); the release checklist requires the real key.

## Jobs and secrets

`.github/workflows/catalog.yml` runs two jobs on one workflow:

| Job | Cron | Does |
|---|---|---|
| `discovery` | `23 * * * *` (hourly) | `discover.py` → candidates PR (`bot/catalog-discovery`) |
| `scores` | `41 4 * * *` (daily) | `scores.py` → sign → PR (`bot/catalog-scores`) |

Both open or update a PR against the catalog repository; neither pushes to its
default branch. Required configuration on the catalog repository:

- variable `CATALOG_REPO` — `owner/vegajet-catalog`;
- secret `CATALOG_REPO_TOKEN` — token that can open PRs there;
- secret `CATALOG_SIGNING_KEY` — the private key JSON, piped into `sign --key -`
  and never written to a tracked path (the job fails if the key text appears in
  the checkout).

The server never sees a private key and the repository never stores one; a
leaked CI log cannot yield the key because it is never printed.

## What the signature does and does not cover

- Covers: every value in `catalog.json` (URLs, hashes, sizes, scores) and the
  key id.
- Does not cover: the `.sig` file's `signed_at` (no expiry; rotation is by key
  id, not by clock), the review prose, or the model files themselves — those are
  checked against the `sha256` recorded inside the signed catalog.
- Does not make a bad entry good: the bot + human review gate is still what
  decides `status: recommended`.

## Tests

```sh
python3 -m unittest discover -s tests/python -p 'test_catalog_sign*.py' -v
```

Covers the RFC 8032 test vectors (section 7.1, tests 1–3), canonical-form
stability, tamper and rotation rejection, the `vegajet fit` hook (VJ-E0041 on a
bad signature, VJ-E0039 when nothing is supplied), and both jobs against a
mocked HTTP layer — no network in tests.
