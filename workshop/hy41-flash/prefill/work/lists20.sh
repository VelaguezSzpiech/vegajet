#!/bin/bash
# lists20.sh build|replay|compare   decode and draft launches of prefill-draft against those of 1e9e7784, launch by launch, on the CPU (stand-in for the cards, tests/hy41_replay_kfd.cpp). Same arms, texts and lists as draft2/work/bf-replay.sh.
set -eu; R=/srv/dev/projects/hy41-flash; S=$R/prefill/src-draft; B=/srv/dev-bulk/builds/hy41/prefill/lists; C=/srv/dev-bulk/builds/hy41/decode3/climb8; H=$R/heavy.sh; mkdir -p $B/{before,after,tmp,src-before}; export TMPDIR=$B/tmp
case $1 in
build) [ -e $B/src-before/tools ] || git -C $S archive 1e9e7784 | tar -x -C $B/src-before
  for w in before after; do D=$S; [ $w = before ] && D=$B/src-before; cd $D; F="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -I. -I$C/cmake/generated -Iinclude -I/usr/include/libdrm"
    $H timeout 900 $F -Wall -Wextra -c tools/hy41_engine.cpp -o $B/$w/engine.o; $H timeout 600 $F -w -c core/gguf_reader.cpp -o $B/$w/gguf.o; $H timeout 600 $F -w -c $S/tests/hy41_replay_kfd.cpp -o $B/$w/kfd.o; g++ $B/$w/{engine,gguf,kfd}.o -lpthread -ldl -o $B/$w/replay; sha256sum $B/$w/replay; done;;
replay) for s in climb81 mix; do for w in before after; do sed "s|^R=.*|R=$R; B=$B; O=$C; G=\$R/ref/work/golden; M0=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; T=\$B/tmp/vars.\$1.\$2|" $R/draft2/work/bf-replay.sh > $B/tmp/replay.$w.$s.sh; $H bash $B/tmp/replay.$w.$s.sh $w $s > $B/$s-$w.log 2>&1 || true; echo "$s $w $(tail -1 $B/$s-$w.log)"; done; done;;
esac
