set -e
C="-O2 -Wall -Wextra -std=c++17 -pthread -ffunction-sections -fdata-sections -I/srv/dev/projects/ds41-iq1m/dsdense/work/qual6 -I/srv/dev/projects/ds41-iq1m/dsdense/src -I/srv/dev/projects/ds41-iq1m/dsdense/src/include -I/srv/dev/projects/ds41-iq1m/dsdense/src/tools -I/usr/include/libdrm -I/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/gen/generated"
D="/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build"
S="/srv/dev/projects/ds41-iq1m/dsdense/src"
{ grep -h '^core/' /srv/dev/projects/ds41-iq1m/main/work/t43/srcs; echo tools/ram_t1_compare.cpp; } | sort -u | grep -v 'tools/' | xargs -P2 -I{} sh -c 'nice -n19 g++ $C -c $S/{} -o $D/o/$(basename {}).o 2> $D/o/$(basename {}).err || { echo FAIL {}; grep -m3 error $D/o/$(basename {}).err; }'
[ -f /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/core.a ] && rm -f /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/core.a
ar rcs /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/core.a $D/o/*.o
nice -n19 g++ $C -c qual6/ram_t1_decode.cpp -o /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/o/ram_t1_decode.o 2> /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/ram.err || { echo FAIL_T; grep -m5 error /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/ram.err; exit 1; }
nice -n19 g++ -pthread -Wl,--gc-sections /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/o/ram_t1_decode.o /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/core.a -o /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/ram_t1_decode 2> /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/link.err || { echo LINK; grep -m8 undefined /srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/link.err; exit 1; }
echo built
