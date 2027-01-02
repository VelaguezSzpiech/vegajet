# ref.sh NAME [SEED]: CPU reference on S for the 8 test tokens, in resumable parts
cd /srv/dev/projects/ds41-iq1m/iq1s/work; d=$PWD/cpu/$1; mkdir -p $d; a=(); [ -n "${2:-}" ] && a=(--noise-seed $2)
for l in {0..20}; do [ -e $d/l40.pt ] && break; bash ../../astra/work/py14 ../src/tools/ram_t1.py $MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s cpu/decode.so $MNT/ai-active/models-engram/deepseek-v4.1-flash-1214 $d --layers 6 "${a[@]}" > $d/$l.log 2>&1 || { tail -2 $d/$l.log; [ $l -gt 1 ] && [ ! -e $d/l00.pt ] && break; }; done
grep -h greedy $d/*.log; ls $d/*.pt | wc -l
