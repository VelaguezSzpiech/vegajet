# crit.sh NAME FLAGS... : sent of a build, then the same build with the cells arriving 1.0 us after the last one was sent; keeps the timelines NAME_w.CARD
cd /srv/dev/projects/hy41-flash/ffn/trips; W=/srv/dev/projects/hy41-flash/ffn/work/trips2 D=/srv/dev-bulk/builds/hy41/ffn/trips2 M=/srv/dev-bulk/builds/hy41/draft2/eng14/mod; n=$1; shift; mkdir -p $D/$n.d; export KEEP=$D/$n.d TMPDIR=$D/$n.d SIM_TLW=0
run(){ python3 -B /srv/dev/projects/hy41-flash/ffn/work/cold/ls.py /srv/dev-bulk/builds/hy41/draft2/trips/dump.txt $M $D/$1.hsaco time | /usr/bin/grep "^card\|^PASS\|^FAIL\|Not" | sed 's/ layer.*->/ ->/; s/bytes written.*different.*//'; }
bash $W/hc.sh $n ops/kernels/vj_hy41_split_last.hip -ffp-contract=off "$@"; run $n > $D/$n.r1; cat $D/$n.r1
S=$(sed -n 's/.*sent \([0-9.]*\) .*/\1/p' $D/$n.r1 | sort -g | tail -1); N=$(python3 -c "print(max(1,int(($S+1.0-2.0)*1725/57)))"); echo "last sent $S, loops $N"
bash $W/hc.sh ${n}_w ops/kernels/vj_hy41_split_last.hip -ffp-contract=off "$@" -DVJ_HY_SIM_LOOPS=$N; run ${n}_w
