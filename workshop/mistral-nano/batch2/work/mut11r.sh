# mut11r.sh NAME FILE 'old' 'new': emulator with one change, only the steps of 5 to 8 rows; at most 6 processes
W=/srv/dev-bulk/builds/m5n/batch2/work; S=$W/../src; m=$W/mut_$1; rm -rf $m; mkdir -p $m
(cd $S && git archive 39d602f ops core tests/m5n_fast_emu tests/m5n_gate_emu tools/m5n) | tar -x -C $m
python3 - "$m/ops/kernels/m5n/$2" "$3" "$4" <<'P' || exit 3
import sys
p,a,b=sys.argv[1:]; s=open(p).read(); assert s.count(a)==1,(a,s.count(a)); open(p,'w').write(s.replace(a,b))
P
CASES='^exact' JOBS=6 nice -n 19 sh $m/tests/m5n_fast_emu/run.sh $m/emu > $W/mut_$1.log 2>&1; rc=$?
echo "$1: rc=$rc $(grep -c 'comparisons' $W/mut_$1.log) runs $(grep -c '^FAIL' $W/mut_$1.log) failures; $(grep '^FAIL' $W/mut_$1.log | sed 's/.*: \([a-z].*\): .*/\1/' | sort | uniq -c | sort -rn | head -4 | tr '\n' ';' | cut -c1-200)"; rm -rf $m
