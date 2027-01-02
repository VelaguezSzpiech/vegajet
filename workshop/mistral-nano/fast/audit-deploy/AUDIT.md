# Wave 3 pre-install audit — goal §§3, 7, 9

**0 P0, 0 P1.** Offline source and staged-artifact review only. No installation, services, GPU, queue, agents, network or user histories accessed. This is not the final installed-server sign-off.

## Isolation and recovery

- Counted 1,737 distinct paths in `../PROTECTED.sha256`. Independently verified all 1,735 project entries. The two home launcher entries were excluded from my reads; `../protected-checks.tsv` records 1,737/1,737 before installation. `../protect` checks count and digests; `../wave-3/deploy.py:apply` calls it before and after install and following rollback. No post-install result yet.
- Independently verified all three `../wave-3/install` manifests and compared `nano-fast`, `nano.py` and `m5n_tok.py` byte-for-byte against staging. `package.py` copies the frequency map and separates Q8/Turbo engines and code objects. Engine lookup defaults to the executable's directory. The shared Tekken JSON is a protected read-only input.
- `deploy.py:plan/apply` targets nine staged docs, five shared client/Pi entries, six settings files across three homes, and two new launcher links. It rejects an existing production tree and checks lexical and resolved targets against protection. The project `nano-delegate` and `SWARM.md` are absolute links into release; `swap` replaces the links themselves, not release sources. Before publication it records absence, link text or file mode and hashes, saves link contents or regular copies, and writes `backup.json`. Individual swaps are atomic; caught failures reverse completed swaps. This is not crash-atomic across directories. Actual home command resolution and backups remain unverified.

## Active wiring versus tests

- `install/nano-fast` selects the bank by invocation name, checks 8137 and manifests, requests three cards/175 W/1,800 s with disconnect handling, verifies the grant and passes a monotonic deadline. `vj_m5n_engine.cpp:3766–3803,4163` estimates queued reads plus output, prints the estimate and refuses over-budget work. `M5N_SESSION_DIR` selects `/srv/ai/work/nano-fast/sessions-{fast,fast-turbo}`. `m5n_retained.inc:147–177` and `m5n_resident.hpp:open` actually use it for optional exact disk spill, not chat transcripts; failed ownership, mode or lock checks can fall back to memory.
- `nano.py:fast_admit/models/Engine.run` advertises 1,048,576 / 1,048,576 / 524,288 / 262,144, checks four independent lanes and reserves only the incoming request under lock. A long request consumes two slots. Profile mismatch is rejected when supplied. `nano_delegate.py` rejects a fifth Fast task before dispatch, checks server identity, preserves legacy Q8/`--turbo`, the original HOME/cwd/profile/name history key, 16,384 default, 65,536 ceiling and capped-thinking retry. Its returned context limit is metadata, not a reservation.
- `pi-swarm` → `nano-swarm.ts` → `pi-nano` passes the profile and worker count, sends prompts on stdin and preserves legacy `.pi/nano-long/workers/<parent>/<lane>.jsonl`. Fast uses `.pi/nano-{fast,fast-turbo}/workers/...` under the invoking HOME. `nano-budget.js` registers the Fast provider and pins requests. `test_m5n_pi.mjs:67–145` uses stand-ins for Pi/status/worker execution; the settings test reads settings, not a live completion. `staged-checks3.log` reports passing client, server and Pi checks, not installed behavior.
- `legacy/runs/protected3254e2a4/summary.txt` reports Q8 PASS for 8/9/10, recall, isolation, status, lease and 17 diagnostics. `driver/legacy_regression_driver.py` compares separate temporary client homes; its lease checks cover client environment and lane locks, not GPU deadlines. This is neither Turbo coverage nor the required post-install Swarm batch.

## P2 and remaining gates

- `integration/docs/m5n-SWARM.md:38` says Pi uses whichever profile is running. Unpinned wrappers accept only legacy Q8/Turbo; Fast requires explicit selection. Qualify that sentence in `docs.py` and distinguish raw HTTP without `nano_profile`. The examples name the requested harnesses but do not establish that each was tested.
- `deploy.py` relies on Python assertions for preconditions and review gates. Reject optimized Python explicitly or replace those assertions with unconditional checks. `wave-3/proof/review.md` was absent at inspection; normal execution correctly blocks pending that separate review. This report is not that file.
- Coordinator still needs installed-path and three-HOME verification, §9 hardware/context and real two-turn Pi evidence, status/1/2/4/tool runs, both agy discoveries, updated-client Swarm smoke, full protected recheck, final audit, local records and shutdown evidence. No completion or speed claim.

VERDICT: PASS
