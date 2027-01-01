F="-DVJ_HY_FLAT -DVJ_HY_VGPR=48 -DVJ_HY_TWO -DVJ_HY_WHATIF_NO_U"
r(){ bash /srv/dev/projects/hy41-flash/ffn/work/trips2/hc.sh x$1 ops/kernels/vj_hy41_split_last.hip -ffp-contract=off $F -DVJ_HY_SIM_LOOPS=$2; mkdir -p $D/x$1.d; KEEP=$D/x$1.d TMPDIR=$D/x$1.d SIM_TLW=1 python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/ls.py /srv/dev-bulk/builds/hy41/draft2/trips/dump.txt /srv/dev-bulk/builds/hy41/draft2/eng14/mod $D/x$1.hsaco time | /usr/bin/grep "^card" | sed 's/ layer.*->/ ->/; s/bytes written.*//'; }
cd /srv/dev/projects/hy41-flash/ffn/trips; D=/srv/dev-bulk/builds/hy41/ffn/trips2
echo "966, router cells late"; r a 121; echo "966, router cells 0.35 us earlier"; r b 111; echo "966, no delay"; r c 1
export LS_PAR='{"dram": 450.0}'; echo "776"; r d 141; r e 131; export LS_PAR='{"fetch": 100}'; echo "fetch 100"; r f 122
