cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=3 REAL=1
SUMMARY=$PWD/h4/sim-q5k_3072-t160.json TOK=160 ONLY=q5k_3072 systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 simg/forecast h4/dn pre32/mod h4/b < /dev/null > h4/sim-q5k_3072-t160.log 2>&1; grep -E "RESULT|dense |FAILED" h4/sim-q5k_3072-t160.log
