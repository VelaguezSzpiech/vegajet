mk () 
{ 
    n=$1;
    f=$2;
    shift 2;
    ./dsbuild.sh $n "$f" "$@" | cut -c1-230;
    for p in "23 iq4xs" "21 iq3s" "18 iq3xxs";
    do
        set -- $p;
        if [ -f $B/$n/down$1.hsaco ]; then
            cp $B/$n/down$1.hsaco $B/$n/vj_hy41_down_rows_$2.hsaco;
        else
            cp $B/base/vj_hy41_down_rows_$2.hsaco $B/$n/;
        fi;
    done;
    ( cd $B/$n;
    for q in vj_*.hsaco;
    do
        echo "$(sha256sum $q | cut -d' ' -f1) $(stat -c %s $q) $q";
    done > SHA256SUMS )
}
sm () 
{ 
    ./dssim.sh $1 $2 down24 down12 down5 > /dev/null;
    echo "$2 k=2/3/4: $(for l in 24 12 5;
do
    for k in 2 3 4;
    do
        grep "layer $l routes 0 k=$k" down/$2.log | grep -oE '[0-9.]+ us,' | head -n 1 | tr -d ' us,';
    done | paste -sd/;
done | paste -sd' ') $(grep -cE 'differing bits [1-9]|FAIL' down/$2.log) bad"
}
