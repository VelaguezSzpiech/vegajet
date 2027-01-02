#!/bin/bash
# arms8.sh   Lists, guard, waits and code lists of the merged source: today's base, the same without lin, and split_q in its place. Through ../../sim.sh.
set -o pipefail; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split8; export TMPDIR=$O
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
timeout 400 $O/test_lists $W $U+lin+split_r2@card@lines@ahead,$U+split_r2@card@lines@ahead,$U+split_q+split_r2@card@lines@ahead,$U+split_q+split_r2@log@card@lines@ahead --direct 2>&1 | grep -E "PASS|FAIL|REFUSED|rror|refused"; echo lists rc $?
for a in +lin +split_q; do python3 tools/hy41_wait_resources.py $O/mod | timeout 300 $O/test_waits $U$a+split_r2@card@send@ahead 2>&1 | tail -3; echo waits $a rc $?; done
for a in lin:+lin q:+split_q; do n=${a%%:*}; $O/arm_list $U${a#*:}+split_r2@card@lines > $O/list-$n.txt || echo arm_list FAIL; python3 tools/hy41_icache.py $O/mod $O/list-$n.txt --emit $O/pack-$n.txt | tail -1; done
grep -E "split_(in|norm)|lin_" $O/pack-*.txt; diff <(grep -o 'vj_hy41[a-z0-9_]*' $O/pack-lin.txt | sort -u) <(grep -o 'vj_hy41[a-z0-9_]*' /srv/dev-bulk/builds/hy41/attn/lin/bundle/pack-lin.txt | sort -u) && echo "code list of the base: same kernels"; sha256sum $O/hy41_engine; echo ARMS DONE
