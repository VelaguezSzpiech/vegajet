---
name: engram-no-drive-move
description: Decided 2026-12-22 - do not move the Engram files to another drive for speed; look for software ways first; a few tok/s are not that important
metadata:
  type: feedback
---
The user turned down copying the 95 GB Engram layer 1 file to the system NVMe drive (2026-12-22) and asked to explore other, more efficient ways first.
**Why:** a gain of a few tok/s is nice but not that important right now, so it does not justify switching drives.
**How to apply:** do not ask again about moving the files; prefer changes in the engine (fewer or better ordered reads, data kept in RAM). Put effort into larger levers before gains of a few percent. See [[priority-raw-then-speculation]], [[raw-decode-goal-200]].
