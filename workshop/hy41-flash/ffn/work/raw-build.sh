#!/bin/bash
# raw-build.sh   engine of hy41/ffn-raw, modules of eng9 plus the site kernels of this lane
O=/srv/dev-bulk/builds/hy41/ffn/raw; E=/srv/dev-bulk/builds/hy41/draft2/eng10; cd /srv/dev/projects/hy41-flash/ffn/raw
mkdir -p $O/run/mod $O/run/obj; cp -u $E/mod/*.hsaco $O/run/mod/; rm -f $O/run/mod/site4_send64_duo.hsaco; cp $O/mod/site_in4.hsaco $O/run/mod/
(cd $O/run/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
OUT=$O/run ../../heavy.sh timeout 1200 tools/hy41_build.sh gates engine > ../work/raw-build.log 2>&1; echo "rc=$?" >> ../work/raw-build.log
g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/real_arms >> ../work/raw-build.log 2>&1; echo "arms rc=$?" >> ../work/raw-build.log
g++ -std=c++20 -O2 -w -I. tools/hy41_arm_list.cpp -o $O/arm_list >> ../work/raw-build.log 2>&1; echo "list rc=$?" >> ../work/raw-build.log
