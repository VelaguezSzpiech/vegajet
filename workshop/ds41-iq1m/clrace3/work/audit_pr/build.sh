# repeat of the build and the lane's checks, one compile at a time, in my own folder
Z=/srv/dev-bulk/builds/ds41-iq1m-clrace3; T=/srv/dev-bulk/builds/ds41-iq1m-clctx; A=$Z/audit_pr; export TMPDIR=$Z/tmp; cd $A/src; N="nice taskset -c 0-8,12-20"
I="-I$T/gbuild-ship/generated -I. -Iinclude -Itools -I/usr/include/libdrm"
$N g++ -std=c++17 -O3 -DNDEBUG -fopenmp $I -c tools/iq_prefill_decode.cpp -o $A/m.o && cmp $A/m.o $T/probeb/obj/iq_prefill_decode.o && echo OBJECT EQUAL
O=$(ls $T/dec3b/obj/*.o | grep -v 'iq_prefill_decode\|iq_tile_prefill'); $N g++ -o $A/iq $A/m.o $O -fopenmp -lpthread -ldl && cmp $A/iq $T/probeb/iq && echo IQ EQUAL
for x in "spec_pass -fno-access-control" "chat_run -fno-access-control" "iq_prefill_flow_m6 -DVEGAJET_CPU_ONLY" "spec_arms -DVEGAJET_CPU_ONLY" "spec_long -DVEGAJET_CPU_ONLY" "spec_hunt -DVEGAJET_CPU_ONLY" "iq_prefill_rollback -DVEGAJET_CPU_ONLY"; do set -- $x
 $N g++ -std=c++17 -O1 -fopenmp $2 $I tests/test_$1.cpp $O -o $A/t_$1 -lpthread -ldl 2>&1 | grep -m2 error; OMP_NUM_THREADS=1 $N timeout 900 setarch -R $A/t_$1 > $A/$1.out 2>&1; echo "$1 rc=$? $(tail -1 $A/$1.out | cut -c1-120)"; done; echo BUILDDONE
