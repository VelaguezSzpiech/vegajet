# Session G — multi-turn and multi-session agent state

**Offline candidate, not installed.** `hy41/s1227b-spg` at `c8cbdc23`, parent `bab54646`. `patches/G-01-sessions.patch` includes C-10/C-11; do not apply them twice. Device validation requested separately in `requests/G-sessions.md`. No GPU access, changes to kernels, model, production, cooling, queue or installed launcher. This reduces repeated reading before the first token; it does not accelerate the generation kernel.

## Decision and evidence

Rank at start, using D's measured M3 certification in SCOREBOARD.md: (1) save complete reader cuts across conversation switches and restarts — 62,565/196,012-token misses **236,803/837,777 ms** versus live **385/1,090 ms**, snapshot **1,196/1,858 ms**; (2) share just a stable system + tools cut across related agents; (3) retain historical cuts for edits and rewind. Those device timings are historical opportunities, not a paired comparison or a forecast for the new path. Legacy live reuse is still cheaper when valid. The old optional two-entry RAM cache was limited to 32K and saved *after* reading the tail; it is not the basis of the new importer.

### Measured on the CPU stand-in only

Live HTTP server, Hy tokenizer/template and M3 31/128 reader, TP3 simulated transfers and launch validation, stock, max 8 generated IDs per request. Local `sprint-1227b/sessions/*-A.jsonl` and `*-B.jsonl`: replay recorded user text, assistant text/tool calls and tool results, no reasoning blocks. These are reconstructed coding prompts, not byte-for-byte copies of the original provider requests. The shared system is the real repository AGENTS.md with compact read/bash schemas. No raw transcript in the patch. A derived branch edits the beginning of the last tool result. Timing is server request-to-first-token including tokenization, capture and any new checkpoint writes. Single runs, not a speed gate.

| Replay | Tokens | Kept | Miss incl. save | RAM after B | Restart disk hit | Verified file |
|---|---:|---:|---:|---:|---:|---:|
| A turn index 12, Q8, context 131,072 | 64,924 | 64,896 | 43.792 s | 1.643 s | 2.491 s | 640,050,092 B |
| A turn index 160, Q5, context 1,048,576 | 197,307 | 197,248 | 130.705 s | 2.929 s | 5.635 s | 1,394,712,744 B |

* `spg/work/deep.log` (593ce81b plus client turn selection): A12 → B1 → A12 → actual process restart → damaged B1 → A12 → next real A13. A13 (66,924 IDs) reused 64,896, **6.160 s including a new checkpoint vs 40.867 s fresh/off**. A12 capture incl. verified write 3.544 s, A13 3.386 s. Repeated disk saves can dominate short appends; pick RAM-only if restart reuse isn't worth the write traffic.
* `spg/work/stripe.log` (final build): 197,248 crosses the 190,464-token ownership change. Capture incl. verified write 10.428 s. 1,330 MiB resident after A; 1,399 MiB after B. In both restart runs an on-disk B payload byte was flipped; B returned `miss`, 0 reused, and was rebuilt, while A still restored. Cache files were in private temporary directories and removed by the test. No production prompt dumps.
* The restart numbers start **after READY**. They exclude loading the engine and startup identity hashing. For the zero-weight simulator only, the external test harness uses its executable to represent the dummy model files in the fingerprint. The actual server has no shortcut: it reads and hashes every weight, overlay (unless stock), table, draft, code list, module, executable, tokenizer, template and serving-code artifact plus semantic command/config and runtime switches at disk-mode startup. This adds unmeasured startup time. Use immutable assets.
* The CPU stand-in always generates zero IDs. It exercises control flow, exact prefix matching, address checks and real bytes through OpenSSL and the filesystem. It **does not prove device logits, token parity, real replica equality or transfer bandwidth**. The backing filesystem was the permitted `$DEV_BULK` **SATA SSD**, with warm page cache possible, not a cold NVMe benchmark. This is a local filesystem backend suitable for an approved NVMe directory; none is assigned to caches on this rig. No NVMe SLA or device speedup claimed.

Staged runtime paired replay (`spg/work/staged.log`, 4,096 context, 768 MiB RAM, 8 slots, no disk). Seven fresh/off requests first, then the seven in the same order with `multi`:

| Turn | Prompt | Reused | Fresh TTFT ms | Multi TTFT ms |
|---|---:|---:|---:|---:|
| A0 | 1342 | 0 | 1884 | 1969 |
| B0 | 1405 | 1024 | 1772 | 1353 |
| A1 | 2633 | 1280 | 2638 | 1983 |
| B1 | 2696 | 1280 | 2833 | 2065 |
| A2 | 3497 | 2560 | 3582 | 1899 |
| rewind A0 | 1342 | 1280 | 1799 | 1059 |
| edit A2 | 3499 | 2560 | 3130 | 1654 |
| **sum (unrounded inputs)** | **16,414** | **9,984** | **17,637** | **11,982** |

Initial replay `sim.log`: same counts, 16,996 → 11,907 ms. Two additional simultaneous requests for identical A2 from new private scopes got **1,024 shared vs 0 isolated**, not the private A2 cache. The existing HTTP lock serializes engine operations; no concurrent GPU mutation, no new throughput claim. Exact returned ID comparison passed in each pair subject to the zero-output limitation.

## Activation and semantics

Build host only: same merged prompt object and modules as M3, engine object additionally compiled with `-DHY41_SESSION_CACHE`, link `core/hy41_sessions.cpp` and `-lcrypto`. No changes to the legacy default request, `off`, `live` or optional `ram` policy. Server **and** request must opt in. See `tools/hy41_live/README.md` for flags. Example RAM budget `--session-mib 4096 --session-slots 8` with sufficient free host memory. Context >2048 divisible by 128, reader 26/64 or 31/128. For encrypted restart add `--checkpoint-dir ABS_PRIVATE_DIR --checkpoint-key ABS_PRIVATE_KEY --checkpoint-mib N`. Supply an exclusive dedicated 0700 directory on authorized storage, and a separate 0600 file of 32 random binary bytes. No automatic storage location. No other owner, process or application should use that directory.

```python
import secrets
session = secrets.token_hex(32)   # retain per private conversation across turns/restarts
team = secrets.token_hex(32)      # optional, separate capability for trusted related chats
body.update(prefix_cache='multi', cache_session=session, cache_group=team)
# Optional: cache_anchor=8192 before a known branching point in a longer prompt.
```

* Use distinct session capabilities for parallel workers. Group sharing is chat-only: independently render the leading system/developer message plus tools, verify actual token agreement, bound **both export and import**, and never share a user turn. A shared private session means intentional access to all that session's cuts. Loopback capabilities are not multi-tenant authentication: keep them secret; use independent instances/keys/directories for mutually untrusted owners. The server never uses request strings as filenames. See `timings.prefix_source` (`session-ram`, `session-disk`, `miss`) and `usage.prompt_tokens_details.cached_tokens`.
* The unit of reuse is an exact prefill cut, not generated state. Capture at the all-rank completion/status fence **before** the next batch touches the rings. Save the largest 128-aligned cut strictly before the prompt end, optional shared and private anchor cuts, minimum 512. Keep multiple prior cuts; a far edit can reuse only a retained matching ancestor. No approximate LCP reuse. Resume longest validated prefix, RAM first on ties. Force the original fresh reader even for a 1–511 token suffix; run the normal last-token/draft setup. A multi request never mixes legacy generated-row history with reader state. This is why it can cost more than legacy live reuse on an uninterrupted chat.
* C-10/C-11 plan local ≤4 MiB spans and rederive rank-specific stripe lengths. The shorter system cuts also retain the reader's zeroed near rows. Collapse exact byte-equal pages only, preserve dissenting rank copies. No file-supplied device addresses or scratch. RAM LRU, 1–32 entries and total payload/IDs capped at 32 GiB; extra allocator metadata and bounded transfer/crypto scratch apply. Every disk entry must also fit RAM. At 980,096 Q5 rows, planner range 6.71–17.03 GB before IDs/framing, **not measured on a real model**.
* Disk: maximum 32 named slots and 256 GiB configurable total including the one staging object, oldest-first eviction, seven-day authenticated expiry and cleanup on open/write. Exclusive directory lock, private regular files, no-follow, fresh random nonces, OpenSSL AES-256-GCM manifest and body bound by SHA-256 of exact token IDs, namespace, configuration, layout and ordered frames. Full read-back comparison and fsync before atomic rename, sync directory. Expired, wrong-key, wrong-identity, malformed, truncated or modified content cannot be uploaded. Validate the entire object and local rank plan before the first device write. Invalid candidates fall through to a shorter verified cut or fresh processing. Actual device-copy failure stays fatal. A failed disk write can leave RAM-only state; inspect `SESSION disk:` in the server log. There is no background writer or secure erasure promise. Replaying a still-valid identical immutable cut is equivalent; this is not a conversation database.

## Reproduction and gates

From `spg/src`, no GPU. Build/test outputs only under `$DEV_BULK/builds/hy41/s1227b/spg`. Scripts use the existing read-only M3 objects and metadata, plus the designated simulation-only fake runtime. Run timed clients separately to avoid contention.

```sh
export TMPDIR=$DEV_BULK/builds/hy41/s1227b/spg/tmp
bash ../work/build.sh
MEM=1600M ../../heavy.sh bash ../work/check.sh
MEM=4G ../../heavy.sh timeout 380 python3 -B ../work/sim.py candidate-c8cbdc23
MEM=4G ../../heavy.sh timeout 550 python3 -B ../work/deep.py
MEM=4G ../../heavy.sh timeout 480 python3 -B ../work/deep.py 160
```

`check2.log` PASS: short, 2048, mirror and stripe tails through 1M; independent per-pool oracle; replica dissent; default and session-enabled wire; old prefix tests; policy/identity tests; exact match, LRU, quotas, cancellation, short writes via file-size limit, tampering, private file permissions/links, lock, expiry, altered key, format and context. Normal and ASan+UBSan session tests passed. Python tests emitted existing file-handle ResourceWarnings from `hy41_text.py`. `git diff --check` clean. Repository-wide `tools/privacy_audit.sh` **fails** on existing tree/history matches (including model references); added lines and commit identities screened separately with no matching audit patterns. Not a release or publish clearance.

Remaining gates: coordinator-only exact card runs vs fresh with matched token streams and best-logit hashes, per-rank cache bytes, raw/draft, stock/overlay, cancellation, near/stripe boundaries, long 6/6 and actual restart with full fingerprint. Then measure D2H, authentication, cold-file I/O, H2D, suffix, total TTFT, memory headroom and endurance on an authorized medium. Rollback: omit both opt-ins or revert the series. No production changes to undo.
