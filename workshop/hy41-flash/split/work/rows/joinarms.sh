#!/bin/bash
# joinarms.sh build|syntax|lists|waits   join64 in the lists: every launch against the allocations, waits, code list. Through light.sh / sim.sh
set -o pipefail; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
case $1 in
build) g++ -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists_j || exit 1; g++ -std=c++20 -O1 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits_j || exit 1; g++ -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp core/gguf_reader.cpp -o $O/arm_list_j && echo built;;
lists) timeout 900 $O/test_lists_j $W $U@card@lines@mix@ahead,$U+down64@card@lines@mix@ahead,$U+down64+join64@card@lines@mix@ahead --direct 2>&1 | grep -E "PASS|FAIL|REFUSED|rror|refused|differs|line"; echo lists rc $?;;
waits) python3 tools/hy41_wait_resources.py $O/$2 | timeout 300 $O/test_waits_j $U+down64+join64@card@lines@ahead 2>&1 | tail -4; echo waits rc $?;;
esac
