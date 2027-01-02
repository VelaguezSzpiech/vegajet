set -eu
gpuq verify
export M5N_PRIVATE=$PWD/../production/fixture M5N_MEASURE=shapes M5N_STACKED=1
if [ "$2" = fast ]; then export M5N_FAST_READ=1; fi
exec python3 -IB measure.py "$1" 1
