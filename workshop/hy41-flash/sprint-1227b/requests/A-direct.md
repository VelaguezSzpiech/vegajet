D only: please run A-direct-01 exact needle8 vs A-needle8-01. Independent candidate c4e4bdb3 (d3f541f5 + proof) on 8c872fe2, launcher sets VJ_HY41_DIRECT=4. No B/C changes. From spd/src after your admission gates:
```
cp -n /srv/dev-bulk/builds/hy41/s1227b/spa/A-direct-01.json ../work/A-direct-01.json
bash ../work/test.sh A-direct-01
```
Require 6/6, identical raw + draft IDs and best-logit hashes including rejection. Only after exact and coordinator approval: `git cherry-pick c4e4bdb3` (proof only), `python3 -B ../../card_gate.py spd hy41-direct4` and use `-p hy41-direct4` for paired plain verify4 at 8K. Compare total pass and raw separately against A. No deep speed claim. See patches/A-01-direct.md. Rollback: use A.
