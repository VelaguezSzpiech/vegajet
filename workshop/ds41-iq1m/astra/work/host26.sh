set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
bash link14.sh $1
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py ../../main/work/hs25
VJ_IQ_MRI=1 nice -n19 ./t1-$1 --dry /srv/ai/work/*iq1m/*00001-of*.gguf ../../main/work/t22/split22/use.place ../../main/work/hs25 survey-in newdir survey layer-paired
PYTHONPATH=../src/tools nice -n19 python3 -B ../src/tests/test_iq_hc_mri.py
bash prefix21.sh
bash rt22.sh
