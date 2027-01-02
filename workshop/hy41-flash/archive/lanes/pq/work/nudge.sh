#!/bin/bash
# nudge.sh build | run ARM... : whole model on the CPU (llama.cpp exact mode, real weights, all 42 layers, FP16 caches) with rounded activations.
# Arms: base, nudge (one input bit), p3 (24-bit), p2 (16-bit), p20 (20-bit), b17..b22, p2kv (16-bit, FP32 for the matrices that feed the cache). Then nudge_report.py
R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/ref/llama.cpp; O=/srv/dev-bulk/builds/hy41/pq/nudge; G=$R/ref/work/golden
D=/srv/ai/work/hy41-pq/nudge; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; H=${H:-env LONG=1 $R/heavy.sh}
if [ "$1" = build ]; then
  I="-I$B/ggml/src/.. -I$B/ggml/src -I$B/ggml/src/ggml-cpu -I$B/ggml/include"
  $R/light.sh bash -c "set -e; gcc -DGGML_SCHED_MAX_COPIES=4 -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE -DGGML_USE_OPENMP -D_GNU_SOURCE -D_XOPEN_SOURCE=600 -O3 -DNDEBUG -std=gnu11 -w -march=native -fopenmp $I -c $O/ggml-cpu-pq.c -o $O/ggml-cpu-pq.o
  g++ -std=c++17 -O2 -w -I$B/include -I$B/ggml/include $R/pq/src/tools/hy41_ref/hy41_ref_dump.cpp $O/ggml-cpu-pq.o -o $O/dump -Wl,--start-group $B/build/src/libllama.a $B/build/ggml/src/libggml.a $B/build/ggml/src/libggml-cpu.a $B/build/ggml/src/libggml-base.a -Wl,--end-group -fopenmp -lpthread -ldl"; ls -la $O/dump; exit
fi
shift; cd $D; dd if=$G/long.i32 of=long_a.i32 bs=4 count=48 status=none; dd if=$G/long.i32 of=long_b.i32 bs=4 skip=1500 count=48 status=none
export HY_EXACT=1 HY_NAMES=kv_cmpr,k_pe,ffn_out,result_norm
P=$(seq -s, 0 47)
L=; for t in ${TEXTS:-en de code tool long_a long_b}; do case $t in long_*) L="$L $t:$D/$t.i32:0:$P";; *) L="$L $t:$G/$t.i32:0:$P";; esac; done      # TEXTS="code": only some of the texts
for a in "$@"; do
  unset HY_PQ HY_PQ_SKIP HY_NUDGE HY_NUDGE_AT; export HY_NAMES=kv_cmpr,k_pe,ffn_out,result_norm; case $a in base) ;; nudge) export HY_NUDGE=1 HY_NAMES=$HY_NAMES,hc_init;; n[1-8]) export HY_NUDGE=1 HY_NUDGE_AT=${a#n} HY_NAMES=$HY_NAMES,hc_init;; p3) export HY_PQ=8355711;; p2) export HY_PQ=32639;; b*) export HY_PQ=$(( (1 << (${a#b} - 1)) - 1 ));;
   p2kv) export HY_PQ=32639 HY_PQ_SKIP=attn_kv_a,attn_q_a,attn_q_b,attn_k_b;; *) echo "arm $a?"; exit 2;; esac
  mkdir -p $D/$a; s=$(date +%s); $H timeout 1700 $O/dump $M $D/$a 256 64 ${THREADS:-4} $L > $D/$a.log 2>&1; echo "$a rc=$? $(($(date +%s)-s)) s"
done
