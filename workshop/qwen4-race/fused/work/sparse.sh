#!/bin/sh
# sparse.sh BUILD IDS MAXSEQ DEPTH SWITCH...: long contexts, ms per step for 0..DEPTH drafts, first (cool) prefill, tokens equal or not
R=/srv/dev/projects/qwen4-race; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; b=$1; f=$2; q=$3; d=$4; shift 4
for s in none "$@"; do printf '%s %s: ' $f $s
env $s=1 $R/gq3.sh fused-sparse 170 $R/fused/build$b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats 1 --tokens 33 --max-seq $q --mtp-depth $d --baseline $R/fused/work/$f.ids > $R/fused/work/sparse_$f-$s-$b.log 2>&1
awk '/^== chats/{split($5,a,",");m=a[1]} /^prefill/&&!p{p=$8} /^decode/{t[m]+=$12;v[m]+=$8;n[m]++;o[$17]=1} /^DIFFERS/{x++} END{printf "prefill %s |",p; for(m=0;m<4;m++)if(n[m])printf " %d drafts %.2f ms %.0f tok/s (%d) |",m,t[m]/n[m],v[m]/n[m],n[m]; for(k in o)printf " %s",k; printf " differing %d\n",x}' $R/fused/work/sparse_$f-$s-$b.log; done
