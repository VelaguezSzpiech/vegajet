#!/bin/bash
# arms.sh   Lists, waits and code lists of exactly the arms of run_a.sh. No compiling: runs without light.sh, one thread, under 480 MiB.
set -e -o pipefail; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split7; T=/srv/dev-bulk/builds/hy41/line; export TMPDIR=$O
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside
timeout 200 $T/test_lists $W $U+split_r2@card@send,$U+split_q+split_r2@card@send,$U+split_q+split_r2@log@card@send --direct | grep -E "PASS|FAIL"
python3 tools/hy41_wait_resources.py $O/mod | timeout 200 $T/test_waits $U+split_q+split_r2@card@send
$O/arm_list $U+split_q+split_r2@card@send > $O/list-q.txt; python3 tools/hy41_icache.py $O/mod $O/list-q.txt --emit $O/pack-q.txt | tail -1
sed -E 's/vj_hy41_split_(in2|norm2|first2|pick2)\b/&_log/g' $O/pack-q.txt > $O/pack-qlog.txt
grep -E "split_(in|norm)" $O/pack-q.txt $O/pack-qlog.txt
