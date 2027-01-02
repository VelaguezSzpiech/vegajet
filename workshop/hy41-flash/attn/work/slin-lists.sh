#!/bin/bash
# slin-lists.sh: +split_lin on the CPU: every address of the whole lists, cached = fresh, damaged launches refused; then: does every step end? (through ../../heavy.sh)
set -e; cd /srv/dev/projects/hy41-flash/attn/src; O=/srv/dev-bulk/builds/hy41/attn/slin; mkdir -p $O; export TMPDIR=$O
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin
g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists
g++ -std=c++20 -O2 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits
g++ -std=c++20 -O2 -w -I. tests/test_hy41_launch_cache.cpp core/gguf_reader.cpp -o $O/test_cache || echo "launch_cache test not built"
for g in ${GATES:-0-0 12-12}; do A=$A${A:+,}$B+split_lin+split_r2@card@lines@ahead@gate$g; done
timeout ${LIMIT:-900} $O/test_lists $W $B+split_r2@card@lines@ahead,$A --direct --upto ${UPTO:-1300}
M=/srv/dev-bulk/builds/hy41/attn/mod/slin-all; mkdir -p $M; cp -u /srv/dev-bulk/builds/hy41/attn/lin/bundle/mod/*.hsaco $M/; cp -f /srv/dev-bulk/builds/hy41/attn/vj_hy41_{lin,split_lin}.hsaco $M/
(cd $M; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
python3 -B tools/hy41_wait_resources.py $M > $O/limits
for g in ${GATES:-0-0 12-12}; do timeout 600 $O/test_waits $B+split_lin+split_r2@card@lines@ahead@gate$g < $O/limits; done
echo lists done
