# mut.sh NAME FILE 'old' 'new': the emulator test on a copy with one change in ops/kernels/m5n/FILE
W=/srv/dev-bulk/builds/m5n/batch2/work; S=$W/../src; m=$W/mut_$1; rm -rf $m; mkdir -p $m/tools $m/tests
cp -r $S/ops $S/core $m/; cp -r $S/tests/m5n_fast_emu $S/tests/m5n_gate_emu $m/tests/; cp -r $S/tools/m5n $m/tools/
sed -i "s/^for c in .*; do \"/for c in \"3 7 0\" \"4 0 1\" \"router\"; do \"/; /^0 300 0:0 2:13$/d; /^2 300 5:7:2/d; /^[012] 300 [07]:[075] /d; /^2 300 0:298/d; /^2 200/d; /^1 300 0:1/d" $m/tests/m5n_fast_emu/run.sh
python3 - "$m/ops/kernels/m5n/$2" "$3" "$4" <<'P' || exit 3
import sys
p,a,b=sys.argv[1:]; s=open(p).read(); assert s.count(a)==1,(a,s.count(a)); open(p,'w').write(s.replace(a,b))
P
nice -n 19 taskset -c 0-5 sh $m/tests/m5n_fast_emu/run.sh $m/emu > $W/mut_$1.log 2>&1; rc=$?
echo "$1: rc=$rc $(grep -c '^FAIL' $W/mut_$1.log) failures; $(grep '^FAIL' $W/mut_$1.log | sed 's/.*: \([a-z].*\): .*/\1/' | sort | uniq -c | sort -rn | head -4 | tr '\n' ';' | cut -c1-200)"; rm -rf $m
