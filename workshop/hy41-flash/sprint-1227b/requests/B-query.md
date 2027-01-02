D only: please run B-query-01 exact needle8 (baseline A-needle8-01). No speed claim. Candidate parent 8c872fe2, e82c1e99, standalone far_query.hsaco, unchanged scan and layout. VJ_HY41_FAR_QUERY=1 in candidate-only hy41_serve.py. No guard changes.

From spd/src after your gates and coordinator admission:
```
cp -n /srv/dev-bulk/builds/hy41/s1227b/spb/B-query-01.json ../work/B-query-01.json
bash ../work/test.sh B-query-01
```
Require 6/6 recall, raw and draft exact against A; telemetry and deadline as in D.md. If exact, request coordinator-approved paired measurement, no promotion. CPU oracle, ISA and replay: patches/B-01-query.md. Rollback: use A.
