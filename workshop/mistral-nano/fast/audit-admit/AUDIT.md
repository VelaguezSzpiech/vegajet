# Nano fast — early CPU review, goal §§3 and 7

Reviewed `../integration` as an overlay on `/srv/dev/projects/m5n-fast`, compared shared files with `../../release/src`. Paths below are relative to staged `tools/m5n` unless specified. Source fingerprints in `source.sha256`. Not installation approval. No real Pi, HTTP service, GPU, queue, install or source changes. Tests used local HOME, TMPDIR and fixture scratch; Pi tests used argument recorders only.

## P0

None identified by CPU review. Hardware safety and performance are not certified.

## P1 — fix before promotion

1. **64 successive lease refusals permanently stop intake.** `vj_m5n_engine.cpp:3675` gates reads on `reqs.size() < cached.size()+64`. The `-2` branch at 3729–39 clears usage and IDs and returns **before** advancing `cached` at 3740. Even with all lanes idle, no further input (including EOF) is read; the wide loop sees `pool.open()` and spins, and `nano.py:238` waits indefinitely. `probe.py` extracts the staged Backend methods into `backend.inc`; `probe.cpp` uses the real LanePool and FastLease with synthetic input and prefill, no device. At one fixed deadline 64 oversized reads were refused, then a fitting one-token request remained unread through 100 polls (`probe.summary`: requests=64 cached=0 unread=1 open=1). Advance the intake watermark on every dispatched request, including rejection, or track outstanding work separately. Test 65+ rejections followed by success and EOF.
2. **Pi's default timeout is shorter than a cold long read.** `pi-nano` selects fresh `$HOME/.pi/nano-{fast,fast-turbo}`; `nano-budget.js:45–59` registers a model but supplies no timeout policy. Installed Pi `dist/core/http-dispatcher.js:3`, `settings-manager.js:735`, `sdk.js:193–201` default to 300,000 ms and pass that timeout to the provider (`pi-ai/dist/api/openai-completions.js:133`). `nano.py:350–388` sends no headers or streaming data until generation finishes. FastLease estimates 1,454.934 s for 1,047,552 cold tokens; the goal's 18–19 minutes also exceeds five minutes. A disconnected client does not cancel engine work; retries can consume other slots. Stage a lease-compatible HTTP/provider timeout and deliberate retry/compaction policy for each fast home, test the effective settings rather than just argv. `nano-delegate` already uses 1,800 s for POST.
3. **A rejected full prompt can poison later valid requests.** `nano.py:53,224–236` accepts unchecked assistant token IDs and publishes the wire base before parse success. `vj_m5n_engine.cpp:3613–22` only installs a base after successful parsing. `wire.cpp` + `serve.inc` exercise the actual `read_serve` over stdin with staged `encode`/`Engine.run` output. A 9,000-word prefix plus invalid assistant token 262144 was rejected; correcting that tail to 11 twice returned `invalid prefix reference`; resending the full identical valid prompt succeeded (9,021 IDs, `wire.log`). `clients.log` also shows a failed full write left an unsent base. Validate token ranges before publication and invalidate failed bases under the pipe lock with ID matching, or only use acknowledged bases. Test corrected retries and concurrent replacements. Ordinary lease rejection *after* parsing is different: both wire peers already have the base.

## P2 — follow-up

- Rejection is not cache-neutral. `vj_m5n_engine.cpp:3708–26` clears overlapping idle neighbour metadata, then `3383–91` exchanges/restores checkpoints before deciding fit. `probe.summary` shows 64 neighbour tokens becoming zero on a refused long request. This is not a running-chat eviction, but can turn a subsequent hot retry into a cold refusal. Defer destructive changes until admission or preserve/restore cache state.
- `m5n_fast_lease.hpp:25–33` treats a missing deadline as zero; `vj_m5n_engine.cpp:3386` silently skips estimates then. The staged launcher supplies and checks it, but direct fast serving has no fail-closed handshake. Require a deadline for production serving, distinguish offline runs explicitly. Rates 720/60 and 15 s drain are assumptions, not hardware proof.
- Staged `SWARM.md` is identical to live, missing fast routing, the three-chat limit and examples. Staging lacks the production checksums, monitor copy, bank trees and Turbo alias; verify these, backups and harness docs at installation. Merge the engine hunks, do not overwrite newer worktree `M5N_FAST_BENCH` index capture around 1156–1198. The live `nano-delegate` resolves into `release/src`; preserve that separation from the fast server.

## Passing evidence and scope

- `sha256sum --quiet -c ../PROTECTED.sha256` exited 0 (1,737 entries). Shell syntax passed for all three launchers and the inner job shell; Python compilation passed. Static `nano-fast` checks port 8137 and manifests, requests three cards/175 W/1,800 s with description and disconnect stop, verifies the grant and subtracts elapsed time, sets separate profile session paths. Adjacent `../monitor.py` checks 1140 MHz, 30.2 GiB and uses telemetry with UE/DE checks. Engine caps prefill at 32; simulated heat test passed 88/71 pause, 78/64 resume and failed sensors. No actual grant/monitor exercised.
- Staged delegate 12/12, Nano script all three groups, Node 24 Pi 5/5 zero skips. Live thinking-cap fix retained: 16,384 default, 65,536 maximum, closing unfinished reasoning, bounded answer retry, visible completed history only, Pi omitted-turn repair and truncation tests. Legacy Q8/Turbo cases pass. Same HOME/cwd/profile/name intentionally shares delegate lanes with nonblocking locks; separate HOME or profile separates histories. Both Antigravity `nano-long` settings/models link to normal-home files but the directories are distinct. Fast worker paths use HOME/profile/parent key/lane. Recorder tests covered all three HOME values, not real provider startup or concurrent writes to the same Pi session.
- C++20 staged lease and segmented checkpoint tests passed (checkpoint linked with `-lcrypto`), including bad model/layout/prefix/corruption. Worktree arena and wide scheduler passed with staged headers and `M5N_LONG_SWARM, M5N_PACKED, M5N_TEN, M5N_WIDE30, M5N_FAST_ARENA`; interleave and serve CPU tests also passed. Heat test copied with only its hardcoded scratch path redirected. Probe rejected malformed deadlines, one-past-end and 1 ms short; exact fit accepted.
- `clients.py` exercised real Engine locks/read loop over fake pipes: simultaneous 2×1,048,576 and 4×262,144 reservations, blocked extra clients without changing active slots, reordered errors/results and EOF cleanup passed. `fast_admit` limits new arrivals to 1M/1M/524,288/262,144, counts aligned pairs, does not resize existing requests. `arena::available` excludes both prompting and decoding ranges; tests check last legal row and overflow. Lease usage includes serialized unread work and longest batched output; success and rejection clear usage, but the separate intake watermark defect remains.

### Reproduce the additional CPU checks here

```bash
export HOME="$PWD/home" TMPDIR="$PWD/tmp" AI_WORK="$PWD/tmp"
R=/srv/dev/projects/m5n-fast
python3 -B probe.py
g++ -std=c++20 -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -DM5N_FAST_ARENA -I../integration -I"$R" probe.cpp -o probe
./probe >probe.log 2>probe.summary
python3 -B clients.py
g++ -std=c++20 -I../integration -I"$R" wire.cpp -o wire
python3 -B wire_input.py | ./wire
```

`serve.inc` is the frozen `struct Req` and `read_serve` excerpt from the reviewed engine. The probes reproduce the defects; a successful probe exit is not an integration pass.

VERDICT: FAIL
