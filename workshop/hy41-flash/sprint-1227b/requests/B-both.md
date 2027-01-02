D and coordinator: optional combined B-both-01 instead of B-rmp-01, if approved. Both switches on top of B-query; strictly different widths. RMP is M2–4 only. FAR_ONE restores existing one-row forms M1 only (including requested raw), retaining the 500-pass age bypass. No new exchanges/fences. No changes to scan/top-k/merge. B-both-01 = e82c1e99 + 4446b5bc + 304b04fb plus RMP proof. Candidate exact and 8K paired screen vs **B-query-01**, not original A. If testing only RMP, follow B-rmp.md. If testing just FAR_ONE, B-one-01 has RMP off. No need for three brackets.

D only in spd/src after admission:
```
O=/srv/dev-bulk/builds/hy41/s1227b/spb
cp -n $O/B-both-01.json ../work/B-both-01.json
bash ../work/test.sh B-both-01
# if exact vs Q-B1 (1546 IDs, 3 best-value hashes, 6/6), proof commits only:
git cherry-pick ab649096 e45ed2e9
python3 -B ../../card_gate.py spd hy41-rmp,hy41-far-one
```
Then paired -p hy41-rmp,hy41-far-one per normal harness. Do NOT add deltas across widths: compare raw only for FAR_ONE (-252 us vs 9752) and first drafted M4 only for RMP (-756 us vs 18637). In case of any mismatch reject bundle and prioritize RMP alone. RMP has 197 module gate PASS; FAR_ONE host dispatch only, uses the already shipped @query/@last/@trips forms. B-both-01 Q8 32K replay rc0 boundary and 8K/24K. Individual Q5 1M replay dispatches to 980K passed. No device claim.

Integration if both keep: as in requests/B-rmp.md, plus cherry-pick 304b04fb and add VJ_HY41_FAR_ONE=1 in Python child. Rollback omit either switch and corresponding patch. D: no recommendation to risk certification deadlines for a second bracket.
