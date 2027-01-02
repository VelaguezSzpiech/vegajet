set -eu
export TMPDIR="$PWD"
echo pair40=136 > arabi.txt
/srv/dev-bulk/vj-ds41-swarm/fast_lab/compile_hsaco.sh "$PWD/ar.hip" "$PWD/long20_vj_m5n_pair40.co" --max-vgpr 40 --kernarg-map "$PWD/arabi.txt" -- -I"$(realpath ../../src)" -DM5N_LONG_SWARM -DM5N_PACKED
