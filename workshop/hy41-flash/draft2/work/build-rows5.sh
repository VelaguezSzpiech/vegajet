#!/bin/bash
# engine with the merged launches (src) into eng, then the CPU replay of the rows5 arms
D=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/draft2/eng; cd $D/draft2/src
export CXX="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384"   # less memory, same code (13:46: killed at the limit of all lanes)
for i in 1 2; do OUT=$O $D/heavy.sh timeout 580 tools/hy41_build.sh gates engine > $D/draft2/work/build-eng5.log 2>&1; r=$?; [ $r = 0 ] && break; done
[ $r = 0 ] && grep -qa "vj_hy41_rm_core" $O/hy41_engine || { echo "build failed rc $r"; exit 1; }
g++ $O/obj/{hy41_engine,gguf_reader}.o /srv/dev-bulk/builds/hy41/draft2/eng2/replay_kfd.o -lpthread -ldl -o $O/replay && $D/draft2/work/check/replay5.sh 127; tail -1 $D/draft2/work/check/replay-rows5-127.log
