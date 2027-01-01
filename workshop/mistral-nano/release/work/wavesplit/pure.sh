set -eu
export TMPDIR="$PWD"
echo pure5=640 > abi5.txt
python3 -B /srv/dev-bulk/vj-ds41-swarm/fast_lab/autotune_hsaco.py --offline-only --src "$PWD/pure.hip" --grid '{"XC":[0,3],"AUX":[3,0]}' --work-dir "$PWD/$1" --jobs 3 --kernarg-map "$PWD/abi5.txt" --hipcc-flag=-I"$(realpath ../../src)" --hipcc-flag=-DM5N_LONG_SWARM --hipcc-flag=-DM5N_PACKED
