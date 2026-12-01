<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Upgrading `gpuq` to Card-Subset Locking

This repository stages a drop-in card-subset locking upgrade for `gpuq` at [`tools/gpuq_card_subset.py`](../tools/gpuq_card_subset.py). It is kept offline inside the repo so active whole-rig campaigns (such as Campaign E/F) can finish undisturbed before the host binary is swapped.

---

## 1. What Changes

- **Per-card / card-set leases (`holders`):** Replaces the scalar `holder` object in `~/.omp/run/gpuq/state.json` (version 1) with a `holders` list (version 2) of `{id, session, cards, exclusive, pid, started_at, max_sec, reason}` records (while migrating any active version-1 `holder` automatically on load).
- **Subset selection (`--cards`) and default whole-rig `--exclusive`:**
  - `gpuq run --cards 0 ...` and `gpuq run --cards 1,2 ...` lease only the requested cards, export `ROCR_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` to the child process, and run concurrently when card sets do not overlap.
  - Overlapping `--cards` requests and whole-rig requests (omitting `--cards`, or passing `--exclusive`) wait cleanly in FIFO order (with priority ordering) until all requested cards are free and drained.
- **Scoped hardware checks:**
  - VRAM preflight (`mem_info_vram_used`) and RAS polling (`RasWatch`) only inspect the leased card subset.
  - KFD attachment checks recognize processes owned by active holders on disjoint cards so concurrent subset windows do not block each other, while unowned or draining KFD processes still block.
  - Legacy `run/gpu.lock` integration uses shared `flock` (`LOCK_SH`) across concurrent `gpuq` windows so legacy exclusive launchers remain blocked without breaking parallel `gpuq` subsets.

---

## 2. Offline Verification (Safe Any Time)

Run the built-in self-test and unit test suite against a temporary fake sysfs tree (`GPUQ_SYSFS_ROOT`) and temporary state directory (`GPUQ_STATE_DIR`). Neither touches `/dev/kfd`, real sysfs, or live `~/.omp/run/gpuq` state:

```bash
python3 -m unittest -v tests/test_gpuq_card_subset.py
./tools/gpuq_card_subset.py --self-test
```

---

## 3. Swapping In After Active Campaigns Finish

> **Important:** Wait until all active Campaign E/F windows finish before replacing `~/.local/bin/gpuq`. Do **not** swap while a job holds the rig.

1. **Verify the rig queue is idle:**

   ```bash
   gpuq status
   # Expect: FREE  no window held
   #         QUEUE empty
   ```

2. **Back up the existing `gpuq` binary and state file:**

   ```bash
   cp -a ~/.local/bin/gpuq ~/.local/bin/gpuq.pre-subset.bak
   if [ -f ~/.omp/run/gpuq/state.json ]; then
     cp -a ~/.omp/run/gpuq/state.json ~/.omp/run/gpuq/state.json.pre-subset.bak
   fi
   ```

3. **Install the staged upgrade atomically:**

   ```bash
   install -m 0755 tools/gpuq_card_subset.py ~/.local/bin/gpuq.new
   mv -f ~/.local/bin/gpuq.new ~/.local/bin/gpuq
   ```

4. **Smoke-check the installed CLI (read-only status):**

   ```bash
   gpuq status --json
   ```

---

## 4. Usage Examples

```bash
# Concurrent non-overlapping subset jobs:
gpuq run --cards 0 --purpose "smoke card 0" --max-sec 300 -- ./build/vegajet doctor --json
gpuq run --cards 1,2 --purpose "TP=2 run" --max-sec 900 -- ./build/vegajet bench ...

# Whole-rig exclusive job (omitting --cards or passing --exclusive):
gpuq run --purpose "TP=3 perf benchmark" --max-sec 900 -- ./build/vegajet bench ...
gpuq run --exclusive --cards 0,1,2 --purpose "exclusive rig sweep" --max-sec 900 -- ...

# Manual acquire/release with card subsets:
eval "$(gpuq acquire --cards 0,2 --purpose "manual subset")"
gpuq release --token "$GPUQ_TOKEN"
```

---

## 5. Rollback

If you need to revert to the previous single-rig `gpuq`:

```bash
# 1. Wait for any active subset windows to drain:
gpuq status

# 2. Restore the backup binary (and state backup if desired):
mv -f ~/.local/bin/gpuq.pre-subset.bak ~/.local/bin/gpuq
# Optional if reverting state schema:
# mv -f ~/.omp/run/gpuq/state.json.pre-subset.bak ~/.omp/run/gpuq/state.json
```
