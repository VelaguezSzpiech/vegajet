set -eu
export PYTHONPATH=$PWD/../src/tools:/srv/dev-bulk/vj-ds41-swarm/math_engine_workers/w11_dfly2 HOME=$PWD TMPDIR=$PWD OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
exec nice -n19 timeout 50 $MNT/coding/opt/venvs/rocm-kl-lora/bin/python -Bu ../src/tools/ram_t1_dfly.py /srv/ai/work/*iq1m decode.so real20/base /srv/ai/work/ds-v4.1-flash-dfly2-b6 draft.so "$@"
