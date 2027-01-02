# Coordinator only — test the request-local copy index first

Host-only, no new GPU module. Parent M3 `bab54646`. F-02 `ee34b0b3` and F-04 proof `af4c1461`. Each applies independently of F-01. Exact control and isolated speed test requested, **not installed**. No permission or expired live approval implied. `TMPDIR=$DEV_BULK/builds/hy41/s1227b/spf/tmp python3 -B ../../card_gate.py spf hy41-copy-index` from `spf/src` passed. Use slug `hy41-copy-index`. Estimate: mean **250 µs per drafted 980K follow-up round**, not per token. No expected raw gain.

In a new coordinator-owned private copy `$B` of certified M3 (not a symlink, not installed or prod/live):

```bash
F=$DEV_BULK/builds/hy41/s1227b/spf/copy2host
sha256sum "$F/hy41_flash"
install -m755 "$F/hy41_flash" "$B/hy41_flash"
```

Expected `72a2fc6e26ed6f885f8dd4206ff17d46b1a2462917c08a36cf86493d3621dfaf`. Compiled from `ee34b0b3`, includes dormant F-01 dispatch. **Keep the M3 modules unchanged**. In the engine child env in `hy41_serve.py` set `'VJ_HY41_SCREEN_ROWS': '0'` explicitly in both arms (enabling it against M3 modules fails), `'VJ_HY41_COPY_INDEX': '1'` for trial, `'0'` for control, all existing M3 flags unchanged. Regenerate staging hashes and use D's audited admission, watcher, replays and guards. Do not mix with screen or session persistence testing. Under fresh approval only, matching Q5 1,048,576, default overlay; first exact, then uninstrumented control/trial/control. For each admitted service:

```bash
for n in 64000 200000 1000000; do python3 -B "$B/cert.py" 8100 needle "$n" || exit 1; done
```

Require 6/6, identical tokenized prompts and history, generated IDs and best-logit hashes including raw continuation; for this change also identical copied/offered/taken counts, width histograms and round counts. No guard trips/errors; fail closed. Compare `MEASURED SPEC split` mean round, especially the 980K second (drafted) response, and separate `MEASURED COPY` and first answer vs raw. Reject if <250 µs saved/round or committed throughput regresses. Track time to first streamed chunk on early stops and short tool calls. Short 8K smoke cannot exercise this code. Do not use a 180s cold read for this decision; if a live pair isn't authorized, defer. Rollback unset index and restore M3. CPU evidence `../patches/F-02-copy-index.md`.
