<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Keep eligible agent traces on private disks

VegaJet has two different kinds of evidence. A public handoff says **what was tried, what happened, and what to do next**; the judge and [knowledge base](kb/LOOP.md) remain the sources for experiment results. A private session export can contain prompts, code, tool calls, output and personal information. It belongs on the operator's approved storage, **never** in Git, a PR, a container build context, CI artifacts, chat, or the [public workshop](https://github.com/VelaguezSzpiech/vegajet-workshop). That repository deliberately excludes conversation transcripts and backups. IronGate's reviewed kernel replay fixtures are not chat transcripts.

## Required agent behavior

1. **Before a run**, determine whether the owner has approved retention for this particular project, people, recording surface and data class. If not, do not capture or import session content. Never copy credentials, private reasoning not exposed for export, another person's sessions or unrelated work. If an applicable deletion request, legal hold, privacy policy or workplace rule conflicts, stop and refer the decision to the owner; do not silently override it.
2. **For an approved lane**, use its designated export outbox through the harness's supported export or completion hook. Retain the complete approved output, including failed, cancelled and neutral runs, not just wins. Keep any interrupted export as an unsealed partial until the producer can finalize it safely. Do not truncate, rotate, prune, compress over, or delete an original to save space. Do not change any product's cleanup settings on the owner's behalf.
3. **At completion**, run the per-run finish hook documented below. A run is *backed up* only on a zero exit with both verified receipts. Preserve the original and report *backup pending* on failure. An inference/test pass is separate from the backup result. If no approved export is available, mark *not captured*; don't recreate one from hidden provider databases or browser history.
4. **For a public report**, write a newly composed, redacted outcome through the existing handoff/KB process. No raw excerpt, configuration, file path, UUID, receipt, object hash or private restore command belongs there. This feature is not permission to publish, sell, train on, or broadly share retained data. No one needs to upload an archive to run CI.

## Operator setup (opt-in; Linux only)

The repository configures no machine automatically. Choose two **already mounted**, distinct local ext4/XFS filesystems with filesystem UUIDs, ideally encrypted at rest **on different physical devices**. Two partitions can have different UUIDs on the same failing disk; the tool cannot prove physical independence. Use a private, nonsynced staging area and restore area, with the same protection as the final volumes. Do not use network shares, cloud-sync folders, tmpfs for durable copies, bind subdirectories or your OS/root disk as an archive. Use the normal unprivileged owner account. No formatting, mounting, authentication, provider settings or deletion commands are part of setup.

From the repo root, set these values **locally**, never in a tracked file:

- **SETTINGS:** a dedicated owner-only directory outside any checkout.
- **STAGING:** an absolute private, local parent directory outside Git and both archive mounts. Use ordinary, non-hidden component names for staging and storage, not a harness's own data directory.
- **PRIMARY / BACKUP:** the exact mountpoints. Inspect each privately with these read-only commands:
  ~~~sh
  findmnt --mountpoint "$PRIMARY" -o TARGET,SOURCE,FSTYPE,UUID
  findmnt --mountpoint "$BACKUP"  -o TARGET,SOURCE,FSTYPE,UUID
  ~~~

~~~sh
: "${SETTINGS:?set a dedicated private configuration directory}"
: "${STAGING:?set a dedicated staging parent outside both repositories}"
umask 077
export OUTBOX="$STAGING/vegajet-trace-outbox"
export VEGAJET_TRACE_CONFIG="$SETTINGS/vegajet-traces.local.json"
mkdir -p -m 700 -- "$SETTINGS" "$OUTBOX"
test ! -e "$VEGAJET_TRACE_CONFIG" &&
  install -m 600 docs/trace-vault.example.json "$VEGAJET_TRACE_CONFIG"
~~~

Edit **only that private copy**: set `outbox` to the literal absolute path of `$OUTBOX`, both `mount` values and lower-case filesystem `uuid` values from `findmnt`, approved `lanes` (such as `nano-omp`), and the free-space reserve per volume. JSON does not expand environment variables. The example's nulls and empty lane list intentionally cannot run. Keep the config accessible for disaster recovery, separately from both trace stores; it contains private mount metadata but no raw traces or credentials.

The operator must be able to create the fixed `vegajet-trace-vault-v1` directory at each chosen mount root; otherwise have the storage owner precreate **just that empty directory**, owned by the account with mode 0700. Never loosen access to an entire disk. The Linux filesystem must support anonymous temporary files (`O_TMPFILE`), atomic hard-link publication, owner permissions and directory fsync. The tool does not add encryption: **disk encryption is an operator prerequisite for sensitive data**.

~~~sh
# Checks schema, mount identity, owner-private staging, separation and free space; no writes.
python3 tools/vj_trace_vault.py preflight

# Opt-in: enroll empty private roots and create one staging subdirectory per approved lane.
python3 tools/vj_trace_vault.py init

# Dry-run after enrollment: counts only completed, correctly named exports in configured lanes.
# Does not copy or print any trace bytes.
python3 tools/vj_trace_vault.py plan
~~~

`init` can be repeated to add another explicitly approved lane. Every subsequent backup or archive write checks the target mountpoint and filesystem UUID again. An ordinary directory left behind after unplugging a disk is **never** a fallback.

## Wire one lane; prove it with synthetic data first

Configure the **local controller** to pass `VEGAJET_TRACE_CONFIG` to the finish hook, and direct that lane's **explicit, user-approved export** to `$OUTBOX/<lane>`. Workers need not know device UUIDs. Do not mount either vault inside remote/cloud workers. The controller, not an unsupervised model, owns private exports. A lane can identify a harness/model pair; the model does not determine the retention policy.

| Documented surface | Where to integrate |
|---|---|
| Raw worker, Claude Code, Codex CLI, Hermes | [Loop worker definitions](kb/LOOP.md). For each permitted run use a supported, operator-authorized completed export; run the hook in the local controller, outside disposable worktrees. Never recurse into home directories or vendor stores. |
| pi, Vibe, OMP and local Nano/Qwen/HY swarms | The [workshop inventory](https://github.com/VelaguezSzpiech/vegajet-workshop) documents these tools, not a stable export interface. Set an individual output lane in the installed harness/controller if it supports one. If it does not, manually stage an approved export or report “not captured.” |
| Claude/Gemini agent instructions and other repo readers | The alias instructions point at [AGENTS.md](../AGENTS.md). Reading the policy is not proof that the harness captured anything; an actual marked export plus verified receipts are required. |

Review the installed harness's documented export and cleanup policy and any account/workplace restrictions **privately** before enabling a lane. There is deliberately no built-in scan of provider state, old conversations, home directories, environment dumps or arbitrary log folders. No scheduler is installed.

With `nano-omp` included in the config, try this synthetic rehearsal (run the block in one shell with `set -e`):

~~~sh
set -eC  # stop on errors; do not overwrite an existing partial
umask 077
LANE=nano-omp
ID=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
D="$OUTBOX/$LANE"
printf '%s\n' 'synthetic trace-vault rehearsal' > "$D/$ID.part"
# Producers must close the complete export before atomically sealing it; never reuse an ID.
mv -T -n -- "$D/$ID.part" "$D/$ID.ready"
test ! -e "$D/$ID.part"  # a name collision is a failure, not a successful seal
python3 tools/vj_trace_vault.py finish --lane "$LANE" --id "$ID"
# Expected: {"backup_receipt_verified": true, "primary_receipt_verified": true}

: "${RESTORE_PARENT:?choose a private local parent outside Git, staging and both mounts}"
DREST="$RESTORE_PARENT/vegajet-trace-restore"
mkdir -p -m 700 -- "$DREST"
python3 tools/vj_trace_vault.py restore --volume backup --lane "$LANE" --id "$ID" --to "$DREST"
cmp -- "$D/$ID.ready" "$DREST/$LANE.$ID.restored"
~~~

For real runs, replace the **synthetic producer only** with the approved export, not a command that logs every process or all stdout. Use an opaque random ID for each completed version. Write under a fresh partial name and seal only when the producer has finished; leave successful and failed exports in place. If no hook is available, a human can stage one export and run the same command. **No default-off export is silently turned on.**

## Operation and recovery

| Command | What it actually verifies |
|---|---|
| `finish --lane LANE --id ID` | Installs one completed export on the primary, rereads its object, then does the same on the backup. Exits nonzero if either receipt cannot be confirmed. If the second drive is offline, the first copy remains. |
| `archive [--lane LANE --id ID]` | Primary only. Without selectors, catch up all sealed exports in declared outboxes, never descend into subdirectories. Partial files are ignored. |
| `backup` | Catch up all primary receipts to the independent backup and reread the bytes. A nonzero `backup_only_receipts` count flags items present only on the backup for a private review; nothing is mirrored away. |
| `verify --volume primary` / `verify --volume backup` | Read all stored objects and validate each against SHA-256 and receipt size. Extra unreceipted objects are counted, not deleted. A missing reference or damaged object fails the check. Counts verify *what is present*, not that every harness exported every run. |
| `restore --volume backup --lane LANE --id ID --to DIR` | Works without the primary or staging mounted. Verify the byte stream and atomically create **one new** file in an explicit owner-only directory named `vegajet-trace-restore` outside Git and both mounts. Never overwrite an earlier restore. |

Use `python3 tools/vj_trace_vault.py` before each command above. Check capacity regularly; on low space stop new captures for the affected lane and add approved capacity rather than deleting traces. Re-run `archive`, `backup` and `verify` after a disconnect or interruption. A power loss between object and receipt can leave a valid but unreceipted object; retry from the sealed original. Never “repair” a hash mismatch by overwriting either side. Keep the independent copy and ask the owner to investigate.

Each volume stores owner-only immutable-by-tool content objects and receipts keyed by lane/opaque run ID. Equal bytes share one object **on that volume**, never across the two devices. The receipt contains only version, size and digest; names and hashes are still private metadata. The CLI has no network, automatic pruning, source removal or reset mode. Local locks serialize storage operations; they do not stop the swarm from producing concurrent exports. Checksums detect corruption, not malicious changes by someone with write access to both drives. Once staged, the trace data is not re-sanitized by the tool. Missing exports, drive failure, key recovery, retention deadlines and physical separation remain operator responsibilities.

**Local acceptance:** perform the rehearsal on the actual chosen volumes, then repeat backup verification and restore with the primary unavailable; confirm no OS-disk fallback and no unexpected monitoring or uploads. The CPU regression uses generated bytes, real filesystem I/O and a synthetic positive volume-identity probe. It does not certify the workstation's disks, encryption or installed harnesses.
