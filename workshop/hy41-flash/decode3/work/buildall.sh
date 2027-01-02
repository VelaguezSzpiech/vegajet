#!/bin/bash
cd /srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/decode3; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2
for x in kernel cpu core arm_list lists; do ./light.sh bash decode3/work/en2.sh $x 2>&1 | grep -v warning; [ ${PIPESTATUS[0]} = 0 ] || { echo "FAILED $x"; exit 1; }; done
./light.sh bash decode3/work/en2.sh modgate; ./light.sh timeout 100 $O/test_engram2 $W > decode3/work/en2-cpu.log 2>&1; tail -1 decode3/work/en2-cpu.log
./light.sh timeout 200 $O/test_lists $W $C@card@lines@ahead,$C+engram2@card@lines@ahead,$C+engram2l@card@lines@ahead --direct --upto 1100 > decode3/work/en2-lists.log 2>&1; grep "PASS\|FAIL\|REFUSED\|differs" decode3/work/en2-lists.log
./heavy.sh bash decode3/work/en2.sh engine; echo "all rc=$?"
