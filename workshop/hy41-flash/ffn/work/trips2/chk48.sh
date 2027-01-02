cd /srv/dev/projects/hy41-flash/ffn/trips; D=/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt B=/srv/dev-bulk/builds/hy41/draft2/eng14/mod N=/srv/dev-bulk/builds/hy41/ffn/trips2/hand48/mod
export TMPDIR=/srv/dev-bulk/builds/hy41/ffn/trips2/t48; mkdir -p $TMPDIR
echo "== ffn_out"; python3 -B tools/hy41_trips_sim.py $D $B $N/vj_hy41_out_t.hsaco 4
echo "== split_last"; KEEP=$TMPDIR SIM_TLW=0 python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/ls.py $D $B $N/vj_hy41_split_last_t.hsaco bits
echo "== choice"; python3 -B tools/hy41_choice_sim.py $B/vj_hy41_split_last.hsaco $N/vj_hy41_split_last_t.hsaco
