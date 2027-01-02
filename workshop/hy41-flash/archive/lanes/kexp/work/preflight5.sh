#!/bin/bash
# Run only after cpu5, layout and probe builds finish. Does NOT request a card.
set -euo pipefail
B=/srv/dev-bulk/builds/hy41/kexp
[[ $(grep -c 'relL2 .* ok' cpu5.log) == 16 ]]
[[ $(grep -c ': 0 of .* weights differ' layout5.log) == 10 ]]
[[ $(grep -c ' PASS(' gate5.log) == 16 ]]
for a in c1 ro1 base; do
 (cd "$B/hs/$a"; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
done
strings "$B/bin/probe5" > "$B/bin/probe5.strings"
for k in gu_row1_iq3xxs gu_row1_iq2xxs gu_row1_iq2s down_row1_iq3xxs; do grep -x "vj_hy41_$k" "$B/bin/probe5.strings"; done
"$B/bin/probe5" --cpu
curl -fsS --max-time 10 http://127.0.0.1:7799/api | python3 -c 'import json,sys;j=json.load(sys.stdin);print(j["mode"],round(j["clear_at"]-j["now"]));print(*[x["desc"] for x in j["jobs"]],sep="\n");assert j["mode"]=="managed" and not any(x["purpose"].startswith("hy41-kexp-") for x in j["jobs"])'
