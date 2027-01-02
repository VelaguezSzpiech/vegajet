cd /srv/dev/projects/hy41-flash/ffn/trips; D=/srv/dev-bulk/builds/hy41/draft2/trips/dump.txt
python3 -B tools/hy41_trips_sim.py $D /srv/dev-bulk/builds/hy41/draft2/eng14/mod /srv/dev-bulk/builds/hy41/ffn/trips2/hand/mod/vj_hy41_out_t.hsaco 4
python3 -B tools/hy41_trips_sim.py $D /srv/dev-bulk/builds/hy41/draft2/eng14/mod /srv/dev-bulk/builds/hy41/ffn/trips2/hand/mod/vj_hy41_trips2.hsaco 4
KEEP=/srv/dev-bulk/builds/hy41/ffn/trips2 TMPDIR=/srv/dev-bulk/builds/hy41/ffn/trips2 SIM_TLW=0 python3 -B /srv/dev/projects/hy41-flash/ffn/work/trips2/ls.py $D /srv/dev-bulk/builds/hy41/draft2/eng14/mod /srv/dev-bulk/builds/hy41/ffn/trips2/hand/mod/vj_hy41_split_last_t.hsaco bits
