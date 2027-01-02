#!/bin/bash
# s2.sh engine | pack | probe | lists | sim POS      race S2 on the clean branch hy41/attn-s2 (attn/src-s2): real base modules, no new attention core.
# engine, lists: ../../heavy.sh; pack, probe: ../../light.sh; sim: ../../sim.sh
set -e; S=/srv/dev/projects/hy41-flash/attn/src-s2; A=/srv/dev-bulk/builds/hy41/attn; export OUT=${S2OUT:-$A/s2}; R=/srv/dev-bulk/builds/hy41/synth/real26; mkdir -p $OUT/mod $OUT/obj $OUT/pmod; export TMPDIR=$OUT; cd $S
export HY41_PART1=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin; F=@card@lines@ahead
sums() { (cd $1; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS; wc -l SHA256SUMS); }
G=$OUT/cmake/generated; I="-I. -I$G -Iinclude -I/usr/include/libdrm"
case $1 in
engine) tools/hy41_build.sh gates engine; for f in $R/mod/*.hsaco $A/vj_hy41_split_lin.hsaco; do install -m644 $f $OUT/mod/; done; sums $OUT/mod; grep -c VJ_VA_SLIDE $OUT/hy41_engine ;;
pack) g++ -std=c++20 -O2 -w -I. tools/hy41_arm_list.cpp core/gguf_reader.cpp -o $OUT/arm_list
  for a in base split; do x=$B; [ $a = split ] && x=$B+split_lin; $OUT/arm_list $x+split_r2@card@lines > $OUT/l-$a
    python3 tools/hy41_icache.py $OUT/mod $OUT/l-$a --emit $OUT/pack-$a.raw > $OUT/icache-$a.log
    grep -v "^PACK vj_hy41_split_first2\|^PACK vj_hy41_split_pick2\|^PACK vj_hy41_copy" $OUT/pack-$a.raw > $OUT/body
    { echo "PACK vj_hy41_copy 4 vj_hy41_begin"; cat $OUT/body; echo "PACK vj_hy41_split_first2 612 vj_hy41_split_pick2"; echo "PACK vj_hy41_split_pick2 8 -"; } > $OUT/pack-$a.txt; done
  diff <(sort $OUT/pack-base.txt) <(sort $R/pack-lin.txt) && echo "base list = the list of real26"; diff $OUT/pack-base.txt $OUT/pack-split.txt || true ;;
probe) for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do test $OUT/obj/$f.o -nt core/$f.cpp; done
  g++ -std=c++20 -O2 -w -ffp-contract=off $I tools/hy41_lin_probe.cpp $OUT/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $OUT/probe
  for f in vj_hy41_step slice vj_hy41_q8s_attn vj_kfd_base vj_hy41_beside vj_hy41_lin vj_hy41_split_lin; do install -m644 $OUT/mod/$f.hsaco $OUT/pmod/; done; install -m644 $A/vj_hy41_lin_qkg.hsaco $OUT/pmod/; sums $OUT/pmod ;;
lists) W=$HY41_PART1; L=; for g in 32-16 24-12; do L=$L,$B+split_r2$F@gate$g,$B+split_lin+split_r2$F@gate$g; done; L=$L,$B+split_lin+split_r2$F@gate32-16@qk16-0,$B+split_lin+split_r2$F@gate32-8@qk16-8
  g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $OUT/test_lists; g++ -std=c++20 -O2 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $OUT/test_waits
  timeout 560 $OUT/test_lists $W $B+split_r2$F$L --direct --upto 1300; python3 -B tools/hy41_wait_resources.py $OUT/mod > $OUT/limits
  timeout 300 $OUT/test_waits $B+split_lin+split_r2$F@gate32-16 < $OUT/limits; echo lists done ;;
cpu) F="-std=c++20 -O2 -w -march=native -ffp-contract=off -DHY41_EMU -I. -x c++"; L=
  for f in tests/hy41_joined_control tests/hy41_joined_control2 tests/hy41_beside_control tests/hy41_split_lin_control tests/hy41_lin_qkg_control tools/hy41_lin_probe; do g++ $F -c $f.cpp -o $OUT/$(basename $f)_emu.o; L="$L $OUT/$(basename $f)_emu.o"; done
  g++ $L $OUT/obj/gguf_reader.o -o $OUT/probe_cpu; EARLY=32 EQ=32:8,32:16,40:24,8:8 exec timeout 1500 taskset -c 0-5 nice -n 19 stdbuf -oL $OUT/probe_cpu ;;
sim) export VJ_GPU_DEVICES=0 VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4 REPS=1 ROUNDS=1 POS=$2 EARLY=${EARLY:-32} EQ=${EQ-32:8,32:16,40:16,40:24} SUMMARY=/srv/dev/projects/hy41-flash/attn/work/s2-${3:-$2}.json
  exec timeout 900 taskset -c 0-5 /srv/dev/projects/irongate/sim/forecast $OUT/probe $OUT/pmod ;;
esac
