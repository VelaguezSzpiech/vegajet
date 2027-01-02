# mut.sh NAME 'python replace expr old' 'new' : run the emulator test on a copy with one change in the lane kernels
W=/srv/dev-bulk/builds/m5n/batch/work; m=$W/mut_$1; rm -rf $m; mkdir -p $m/tools
mkdir -p $m/tests; cp -r $W/../src/ops $W/../src/core $m/; cp -r $W/../src/tests/m5n_fast_emu $W/../src/tests/m5n_gate_emu $m/tests/; cp -r $W/../src/tools/m5n $m/tools/
python3 - "$m/ops/kernels/m5n/vj_m5n_lanes.hip" "$2" "$3" <<'PYEOF'
import sys
p,a,b=sys.argv[1:]; s=open(p).read(); assert s.count(a)==1,(a,s.count(a)); open(p,'w').write(s.replace(a,b))
PYEOF
nice sh $m/tests/m5n_fast_emu/run.sh $m/emu > $W/mut_$1.log 2>&1; echo "$1: rc=$? $(grep -c '^FAIL' $W/mut_$1.log) failures; first: $(grep -m1 '^FAIL' $W/mut_$1.log | cut -c1-110)"; rm -rf $m
