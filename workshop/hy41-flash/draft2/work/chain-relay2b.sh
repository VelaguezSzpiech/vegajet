#!/bin/bash
# chain-relay2.sh   build, whole-model replay on the CPU, check log, loop steps, card run
cd /srv/dev/projects/hy41-flash/draft2/work; L=check/replay-relay2-127.log
grep -q '^rc=0$' $L && [ "$(grep -ac 'refused calls 0' $L)" -ge 3 ] && ! grep -aqE 'FAULT|FATAL|FAIL' $L && [ "$(grep -a '^EXACT' $L | grep -vc ': 0 of')" = 0 ] && [ "$(grep -ac '^EXACT' $L)" -ge 6 ] || { echo "REPLAY NOT CLEAN"; tail -n 6 check/replay13.out $L | cut -c1-300; exit 9; }
{ cat listsim/picklist.log ../../plain/work/relay_cpu.log; (cd /srv/dev-bulk/builds/hy41/draft2/w2 && ../list/test_rows "ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64" | tail -n 3); grep -aE 'EXACT|address check|QUEUE|CHECK|^rc' $L; echo "simulator 3d90b9a1ce3b"; } > relay-check.log
grep -qE 'FAIL|DIFFERENT|WRONG' relay-check.log && { echo "check log not clean"; grep -nE 'FAIL|DIFFERENT|WRONG' relay-check.log | head -n 5; exit 9; }
l() { python3 -B ../../loop.py draft2 "$@" 2>&1 | tail -n 1 | cut -c1-300; }
l RANK sites+expert_list 2737 2093 "sites 2.4 ms a pass at k = 4, the x8 link alone 1.24 of it (ESTIMATE); list 0.33"; l LOOKUP "plain/work/NOTES.md, hy41_site_link.py, listsim/picklist.log, dead end down_x64_rows"
l PROVE hy41-draft2-relay; l CPU hy41-draft2-relay
exec ./relay2-run.sh relay2
