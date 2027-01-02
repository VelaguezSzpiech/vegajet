#!/bin/bash
# real.sh LAYER...  the q8s kernel against the plain kernel of the step on real weights (through ../../light.sh)
cd /srv/dev/projects/hy41-flash/q8/src; O=/srv/dev-bulk/builds/hy41/q8/emu; F=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
test -f "${F%/*}/VERIFIED-PART1" || exit 1
g++ -std=c++20 -O1 -w -DHY41_EMU -I. tests/test_hy41_q8s_real.cpp core/gguf_reader.cpp -o $O/real || exit 1
rc=0; for l in "$@"; do nice -n 19 ionice -c3 $O/real "$F" $l || rc=1; done; exit $rc
