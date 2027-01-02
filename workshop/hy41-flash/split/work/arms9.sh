#!/bin/bash
# arms9.sh lists|weights|waits   gux64 and down64 in the lists: every launch against the allocations, packed experts against the file, waits, code list. Through ../../sim.sh.
set -o pipefail; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2
case $1 in
lists) timeout 900 $O/test_lists $W $U@card@lines@ahead,$U+gux64@card@lines@ahead,$U+down64@card@lines@ahead,$U+gux64+down64@card@lines@ahead --direct 2>&1 | grep -E "PASS|FAIL|REFUSED|rror|refused|differs"; echo lists rc $?;;
weights) timeout 900 $O/test_lists $W $U+gux64+down64 --weights 2>&1 | tail -2;;
waits) python3 tools/hy41_wait_resources.py $O/mod | timeout 300 $O/test_waits $U+gux64+down64@card@send@ahead 2>&1 | tail -3; echo waits rc $?
  for a in base: x64:+gux64+down64; do n=${a%%:*}; $O/arm_list $U${a#*:}@card@lines > $O/list-$n.txt || echo arm_list FAIL; python3 tools/hy41_icache.py $O/mod $O/list-$n.txt --emit $O/pack-$n.txt | tail -1; done; grep -c x64_ $O/pack-x64.txt;;
esac
