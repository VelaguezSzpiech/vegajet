# crit2.sh NAME FLAGS...  @trips3 (add -DVJ_HY_TWO): router cells and u cells arrive 1.0 us after the last of each was sent on the slowest card. Prints the launch, and when the two polls start
cd /srv/dev/projects/hy41-flash/ffn/trips; W=/srv/dev/projects/hy41-flash/ffn/work/trips2 D=/srv/dev-bulk/builds/hy41/ffn/trips2 M=/srv/dev-bulk/builds/hy41/draft2/eng14/mod; n=$1; shift; mkdir -p $D/$n.d; export KEEP=$D/$n.d TMPDIR=$D/$n.d
run(){ python3 -B $W/ls.py /srv/dev-bulk/builds/hy41/draft2/trips/dump.txt $M $D/$1.hsaco time | /usr/bin/grep "^card\|^PASS\|^FAIL\|Not" | sed 's/ layer.*->/ ->/; s/bytes written.*different.*//; s/, grid.*vgpr/ vgpr/'; }
poll(){ for c in 0 1 2; do python3 $W/ann.py $D/$1.hsaco $KEEP/last.$c | python3 -c "
import sys; r=[(float(l.split()[2])/1725,l.split('\t')[1]) for l in sys.stdin if int(l.split()[0])>=210-($c==2) ]; q=[s for s,t in r if 'glc slc' in t and 'load' in t]; print('polls start %.2f %.2f, group ends %.2f' % (q[0], q[-4] if len(q)>4 else -1, r[-1][0]))"; done; }
C="-ffp-contract=off -DVJ_HY_FLAT -DVJ_HY_VGPR=48"
bash $W/hc.sh $n ops/kernels/vj_hy41_split_last.hip $C "$@"; SIM_TLW=0 run $n | tee $D/$n.r1
A=$(sed -n 's/.*sent \([0-9.]*\) .*/\1/p' $D/$n.r1 | sort -g | tail -1); R=$(sed -n 's/.*router \([0-9.]*\)).*/\1/p' $D/$n.r1 | sort -g | tail -1)
N=$(python3 -c "print(max(1,int(($R+1.0-2.0)*1725/57)))"); echo "sent: router $R, u $A; loops $N"
bash $W/hc.sh ${n}_w ops/kernels/vj_hy41_split_last.hip $C "$@" -DVJ_HY_SIM_LOOPS=$N; SIM_TLW=1 run ${n}_w; poll ${n}_w | tee $D/$n.p
T=$(awk '{print $4}' $D/$n.p | tr -d , | sort -g | head -1); U=$(python3 -c "print(int(max(0,($A+1.0-$T)*1725/57)))"); echo "u poll from $T, u cells there at $A + 1.0: loops $U"
[ $U -gt 1 ] && { bash $W/hc.sh ${n}_u ops/kernels/vj_hy41_split_last.hip $C "$@" -DVJ_HY_SIM_LOOPS=$N -DVJ_HY_SIM_ULOOPS=$U; SIM_TLW=1 run ${n}_u; poll ${n}_u; }; true
