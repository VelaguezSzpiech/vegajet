# compiles only what is missing or older than a header it uses; 4 jobs
set -e; cd /srv/dev/projects/ds41-iq1m/noram/work; S=$PWD/../src; G=$PWD/gen; export TMPDIR=$PWD/o
[ -d gen/generated ] || nice cmake -S $S -B $G -DVEGAJET_CPU_ONLY=ON > cmake.log 2>&1
export S C="-MMD -O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I$S -I$S/include -I$S/tools -I/usr/include/libdrm -I$G/generated"
{ grep -h '^core/' ../../main/work/t43/srcs; echo tools/ram_t1_decode.cpp; } | xargs -P4 -I{} sh -c 'b=o/$(basename {}); [ -s $b.o ] && [ -s $b.d ] && [ -z "$(sed "s/^[^:]*://;s/\\\\$//" $b.d | xargs -n1 | while read f; do [ $f -nt $b.o ] && echo x; done)" ] && exit 0; nice g++ $C -MF $b.d -c $S/{} -o $b.o 2> $b.err || { rm -f $b.o; echo FAIL {}; grep -m5 error $b.err; exit 1; }'
g++ -pthread -Wl,--gc-sections o/*.o -o ram_t1_decode2; echo built
