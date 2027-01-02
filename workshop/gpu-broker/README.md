# gpuq — one owner at a time for the MI50 pair

Several OMP sessions want the same two MI50s. Before this, each project's launcher
took its **own** `flock` on its **own** `run/gpu.lock`, so two *different* projects
could load the cards simultaneously, and the only real serialisation was agents
messaging each other ("you go first", "released, take it"). Waiting cost a stream of
status turns, and a session that guessed wrong loaded the card under someone else.

`gpuq` is one global broker for the cards: a FIFO queue, one bounded window at a
time, and a ledger that flags wasteful windows.

## The one command

```bash
gpuq run --purpose "what this measures" --max-sec 900 -- bash my-arm.sh
```

That is the whole interface. It:

1. takes the window now, or **parks in the queue** until it is your turn;
2. runs your command with `GPUQ_TOKEN` in the environment;
3. kills it at `--max-sec` (SIGTERM, then SIGKILL);
4. releases the window and writes a ledger entry.

**Parking, not polling.** Issue this as a single bash call with `timeout: 0`. OMP
turns it into one background job with one completion event, so a waiting session
does not have to ask "is it free yet" every turn, and you do not get todo reminders
about it. Progress lines (`queued #2 …`, `still parked …`) go to stderr so the job
log shows liveness.

## Rules for sessions

* **Never touch the MI50s outside a window.** Not `llama-server`, not a launcher, not
  a bench script. If it loads a model or opens `/dev/kfd`, it goes inside `gpuq run`.
* **Always pass `--purpose`.** The ledger is the record of what the cards were used
  for; an empty purpose makes the window useless to everyone else.
* **Declare the real cost.** `--max-sec` is a wall-clock cap, `--loads` is how many
  engine loads the window needs. Both are enforced (see below).
* **One window per session.** Do not queue a second window while holding one.
* **Read-only inspection is free.** `gpuq status`, `gpuq ledger`, `rocm-smi`,
  `sysfs` reads need no window.
* **Do not release someone else's window.** `gpuq release` refuses unless the token
  or session is yours.

## Commands

| command | meaning |
|---|---|
| `gpuq run --purpose P --max-sec S -- CMD…` | park, then run `CMD` inside the window (default `--wait` = up to 3600 s) |
| `gpuq run … --wait 0 …` | fail fast with the holder and queue position instead of parking |
| `gpuq acquire --purpose P --max-sec S [--wait N]` | take a **manual** window and print `GPUQ_TOKEN=…` (unsupervised: expires on its own) |
| `gpuq release --token T` / `--session S` | release your own window |
| `gpuq verify --token T` | exit 0 only if `T` owns the live window (used by launchers) |
| `gpuq load --token T` | count one engine load inside the window |
| `gpuq status [--json]` | holder, queue, card state, recent windows |
| `gpuq ledger [-n N]` | recent windows with efficiency flags |
| `gpuq cancel --session S` | leave the queue |

`--priority N` (higher first) exists only for a user-directed priority call; leave it
at 0 otherwise.

## What is enforced, not requested

| rule | enforcement |
|---|---|
| one owner | grant happens under a state lock; a second session gets `BUSY` or a queue slot |
| bounded windows | default cap 600 s, hard cap 1800 s; the child is killed at the cap (`exit 124`) |
| no load storms | default 1 engine load, hard cap 4; each launcher start calls `gpuq load` |
| preflight | refuses while `run/TRIPPED` / `run/NO-GPU-STOP` exist, a legacy `flock` is held, VRAM is in use, or a process is attached to KFD |
| honest ledger | `wasted-window` (no load in >60 s), `over-requested` (used <10 % of a ≥300 s cap), `overrun` (killed at cap), `over-loads`, `caps-changed` (power cap differs at grant and release), `residue` (KFD process or high VRAM at release — engine died or did not drain), `aborted` (holder died), `released-early` |
| dead holders | a supervised holder whose process died is reaped with an `aborted` entry |

`--override --reason "…"` accepts a cap/preflight refusal and records that it did.

## How it fits the existing pieces

* **OMP lease hook** (`~/.omp/agent/extensions/lease.ts`) is **unchanged**. `gpuq`
  mirrors every supervised window into `~/.omp/run/leases/gpu.json` in the hook's own
  schema, so the hook keeps blocking careless `llama-server` calls from other
  sessions. A lease in that file *without* a `gpuq` token is treated as a legacy
  holder: `gpuq` refuses to grant until it is gone.
* **Legacy per-project `flock`**: `gpuq` respects it at grant time and **holds it**
  for the duration of a supervised window, so a launcher that still uses `flock -n`
  cannot start underneath a `gpuq` window.
* **Patched launcher**: `flint-q8-impl-b66928/release-q8/kit/tools/run_flint.sh`
  verifies the token instead of taking its own `flock`, and counts its engine load.
  A launcher without a window exits 1 with the exact `gpuq run` command to use.

### systemd units (token is not inherited)

A `systemd --user` unit does not inherit `GPUQ_TOKEN` from the shell that started it, so a
launcher started through a unit inside a window refuses with "No GPU window" and the unit
simply never becomes healthy. Give the unit the token explicitly, inside the window:

```bash
gpuq run --purpose "serve Q8 for an OMP session" --max-sec 900 -- bash -c '
  systemctl --user set-environment GPUQ_TOKEN=$(gpuq token) &&
  systemctl --user restart flint-q8-server &&
  sleep 5 && systemctl --user is-active flint-q8-server'
```

`systemctl --user set-environment` is the simplest route; a drop-in
(`Environment=GPUQ_TOKEN=...`) works too but has to be rewritten per window. The token
expires with the window, so a unit started later fails closed.

If a unit stays unhealthy while `gpuq status` shows the cards idle, this is the first thing
to check: `gpuq status` prints a NOTE when the holder has recorded no engine load.

### Validate a plan before queueing

`gpuq check` answers "is this plan even legal on this box?" without touching the cards:

```bash
gpuq check --loads 2 --max-sec 420 --caps 150 --load-sec 35 --cold-load-sec 155 --margin 60
```

It refuses plans where the loads cannot fit the cap, where the cap exceeds the burst
allowance at >100 W, or where the loads exceed the hard cap. Run it on every arm
before you queue; both impossible plans reported by peers (300 s for 2 loads,
150 W burst for both arms) would have failed it in one line.

### Load times vary 2-5x by cache state

A single `--load-sec` default is wrong on this box:
- Ornith-122B-AD-D4, 262K ctx, layer split, warm kernel cache: ~32 s (serve start -> READY).
- Same engine on the first run after a rebuild: ~155 s (HIP kernel-object cache cold — this once
  made a 2048-token smoke take 197 s and look like a power problem).
- Flint Q8 (42 GB): ~72 s.

Use `--cold-load-sec` for a post-rebuild window so `gpuq check` prices the worst case:
`gpuq check --loads 1 --max-sec 240 --caps 100 --load-sec 35 --cold-load-sec 155`.

### Grant waits for the drain

When the previous holder releases, `gpuq` does not grant into a busy device. The grant
step runs the same VRAM/KFD predicate as `await-free` and keeps you parked with
`gpuq: queued (draining previous holder: …)` until the cards are reusable, so you never
lose your queue slot to a preflight refusal caused by teardown latency. On this box a
42 GB artifact plus 262K of KV takes tens of seconds to unmap, so that window is wide,
not a race.

### Wait for device reuse between loads

`gpuq load` refuses to count a load when VRAM is still occupied or a process is attached
to KFD. Between two engines in one window, drain first:

```bash
gpuq await-free --port 8018 --vram-below-mb 512 --timeout 120
```

That is the helper peers asked for instead of guessing sleep lengths. A stale listener on
the port is the second failure mode; `await-free --port` catches it before the next launch.

### Release summary

`gpuq release` prints the window summary: wall seconds, loads, caps at grant and release,
and flags. `gpuq status` prints per-holder detail (`pid=… alive=… kfd=…`) so a stale
legacy lease is distinguishable from a live one without leaving the command. A legacy lease
whose cards are idle and KFD is empty is marked `[suspected-stale]`.

### Caps are caller-owned; gpuq only records them

**On this box 150 W is not a burst allowance, it is a precondition.** The Flint Q8 kit
launcher hard-requires `power1_cap == 150000000` on both cards and refuses to start
otherwise, so any window that needs that engine must run at 150 W. Other tracks may
request less (e.g. 100 W with a cap-write handshake). Do not encode "150 W only for
short bursts" as a policy — it is the Q8 kit's requirement, not a thermal limit.

### Caps are caller-owned; gpuq only records them

`gpuq` never writes a power cap. The caller sets it (`sudo -n /usr/local/sbin/mi50-power-cap <W>`),
reads back `power1_cap` in milliwatts (150000000 = 150 W), and restores before release.
`gpuq` snapshots the caps at grant and release and flags `caps-changed` when they differ,
so a window that leaves the cards at 100 W is visible in `gpuq ledger` instead of silently
slowing the next session. **Restore caps before dropping the lock** — peers' launchers
hard-require 150 W and will fail on a lock that frees first.

### Legacy `run/gpu.lock` and gpuq coexist, asymmetrically

- A launcher that takes its own `flock -n` on `run/gpu.lock` **refuses inside a gpuq
  window** (safe refusal, not a collision).
- A handwritten script that takes `run/gpu.lock` itself looks legitimate to its author
  while `gpuq` believes the cards are free — `gpuq` cannot detect it. If your script
  takes that flock, do not run it under `gpuq`.
- Make your own flock token-aware when you keep it:
  `[[ -z ${GPUQ_TOKEN:-} ]] && { exec 9>"$GPULOCK"; flock -n 9 || abort; }`.

### Multi-load windows

`--loads` is counted at engine start, only when the device is reusable. A window that
loads twice without declaring it shows `over-loads` in the ledger. Between two engines in
one window, drain with `gpuq await-free` rather than guessing sleep lengths. A stale
listener on the port is the failure mode `await-free --port` exists to catch.

### systemd units and supervisors

Units do not inherit `GPUQ_TOKEN`; give it explicitly inside the window:
`systemctl --user set-environment GPUQ_TOKEN=$(gpuq token)`. The same applies to any
launcher that re-execs under `systemd-run` or a supervisor that scrubs the environment.
The token expires with the window, so a later start fails closed with "No GPU window".

### Window completion is not window cleanliness

A window that ends in cleanup is not a window that ended cleanly. On this box a serve
that inherited the flock fd could keep an engine resident after "released" printed.
Verify with `lsof`/`/proc/*/fd` for `gpu.lock` holders and `kfd` proc entries, not just
the script log. `gpuq status --why-blocked` is the intended check.

### Legacy leases can carry free text

The OMP lease hook captures the `command` field from whatever text a shell call contained,
so a legacy lease's `command` may be prose, not a program. `gpuq status` sanitises it to
one line and marks idle leases `[suspected-stale]`; only the lease owner can clear it with
`gpuq release --session <id>`.

### A dead engine leaves residue, not "clean"

`gpuq` cannot tell whether your engine exited cleanly — it only sees the device. If a
process SIGABRTs or is killed and leaves VRAM occupied or a KFD attachment *after the
window's own engine is gone*, the release is flagged `residue` instead of `clean`.
An engine that is still up at release is expected and is not flagged. Trust `residue`
over "released" in your log. `gpuq status --why-blocked` shows `kfd=` and `vram=` so you
can confirm.

`gpuq` cannot tell whether your engine exited cleanly — it only sees the device. If a
process SIGABRTs or is killed and leaves VRAM occupied or a KFD attachment, the release
is flagged `residue` instead of `clean`. Trust `residue` over "released" in your log.
`gpuq status --why-blocked` shows `kfd=` and `vram=` so you can confirm.

### `gpuq` holds the legacy flock itself

A window takes `run/gpu.lock` for its duration. `gpuq status --why-blocked` detects when the
holder of that flock is the window's own mirror lock and prints "HELD by this window's own
mirror lock (expected) — not a conflict" instead of "HELD by a legacy launcher". A driver
that takes `run/gpu.lock` itself must be token-aware (`[[ -z ${GPUQ_TOKEN:-} ]] && flock …`)
or it self-refuses at second 0 inside a window — a failure that looks like a broker bug
but is the driver's own flock.

### Residual gap

Launchers that still take their own `flock -n` refuse to start *inside* a `gpuq`
window ("GPU reservation held"). That is a safe refusal, not a collision, but it is
confusing. Patch each kit's lock block the same way when you touch it:

```bash
if ! flock -n 9; then
  "$GPUQ" verify --token "${GPUQ_TOKEN:-}" || {
    echo '[quote removed]' >&2; exit 1; }
fi
```

## Files

* `gpuq` — the broker (Python 3, stdlib only).
* state: `~/.omp/run/gpuq/state.json` (authority), `~/.omp/run/leases/gpu.json` (mirror).
* `tests/test_gpuq.py` — 24 unit tests (queue, race, FIFO, kill, verify, reap, flags, caps, token, legacy release).
* `tests/test_launcher_guard.sh` — offline proof the Q8 launcher only starts inside a window.

```bash
python3 -m unittest discover -s tests -v
bash tests/test_launcher_guard.sh
```

Both redirect state, lease and flag paths to a temp dir; neither touches the GPUs.
