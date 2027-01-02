rows () 
{ 
    for v in "12498 1 0x2000df597ffa" "12498 6 0x20005f5b5ffa" "12480 1 0x2000df597ffa";
    do
        set -- $v;
        for x in 0 60 61 both;
        do
            case $x in 
                0)
                    a=0
                ;;
                60)
                    a=$((1<<60))
                ;;
                61)
                    a=$((1<<61))
                ;;
                both)
                    a=$((3<<60))
                ;;
            esac;
            echo "-- pos $1 rows $2 switch $x";
            VJ_ROWS=1 VJ_FLOW_KA_VRAM=pool VJ_IQ_PLANAR=0 VJ_IQ_PLANAR_Q1=0 OMP_NUM_THREADS=1 taskset -c 0-8,12-20 nice timeout 110 tmp/lo/list mod/m18pf tmp/lo/r.tsv $1 $2 $(($3|a)) 2>&1 | grep -E "PASS|FAIL|keeps|RECORDER|copies" | head -5;
        done;
    done
}
rows
