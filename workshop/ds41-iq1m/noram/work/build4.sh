# lossy + w4 check; own object folder o4 so that queued binaries stay as they are
set -e; cd /srv/dev/projects/ds41-iq1m/noram/work; S=$PWD/../src; mkdir -p o4 tmp; export TMPDIR=$PWD/tmp
export S C="-O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I$S -I$S/include -I$S/tools -I/usr/include/libdrm -I$PWD/gen/generated"
{ grep -h '^core/' ../../main/work/t43/srcs | sed "s#^#$S/#"; ls $PWD/lossy.cpp $PWD/w4_t.cpp; } | xargs -P6 -I{} sh -c 'b=o4/$(basename {}); nice g++ $C -c {} -o $b.o 2> $b.err || { echo FAIL {}; grep -m5 error $b.err; exit 1; }'
g++ -pthread -Wl,--gc-sections $(ls o4/*.o | grep -v w4_t) -o lossy; g++ -pthread -Wl,--gc-sections $(ls o4/*.o | grep -v lossy) -o w4_t; echo built; cat o4/{lossy,w4_t}.cpp.err | grep -c warning
