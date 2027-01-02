set -eu
export TMPDIR="$PWD"
printf 'wave64=640\nmerge64=640\nnorm64=640\n' > abi.txt
python3 -B /srv/dev-bulk/vj-ds41-swarm/fast_lab/autotune_hsaco.py --offline-only --src "$PWD/wave.hip" --grid '{"SPLIT":[4,2],"AUX":[3,0]}' --work-dir "$PWD/$1" --jobs 3 --kernarg-map "$PWD/abi.txt" --hipcc-flag=-I"$(realpath ../../src)" --hipcc-flag=-DM5N_LONG_SWARM --hipcc-flag=-DM5N_PACKED
