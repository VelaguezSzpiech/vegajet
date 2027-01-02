set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1
nice -n19 python3 -B ../../gate/merge_gate.py ../src iq1m/main HEAD
