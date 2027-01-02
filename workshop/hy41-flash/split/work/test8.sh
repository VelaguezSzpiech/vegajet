#!/bin/bash
# test8.sh   Host tests of the merged source. Through ../../light.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split8; export TMPDIR=$O
g++ -std=c++20 -O1 -w -I. tests/test_hy41_upload_guard.cpp -o $O/test_guard; $O/test_guard
g++ -std=c++20 -O1 -w -I. tests/test_hy41_first_case.cpp -o $O/test_first; $O/test_first /srv/dev-bulk/builds/hy41/synth/card42.hyg /srv/dev-bulk/builds/hy41/synth/card42.hyg $O/t
for t in lists:real_arms waits:split_wait; do g++ -std=c++20 -O2 -w -I. tests/test_hy41_${t#*:}.cpp core/gguf_reader.cpp -o $O/test_${t%%:*}; done
g++ -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp core/gguf_reader.cpp -o $O/arm_list; echo tests built
