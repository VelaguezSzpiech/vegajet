# trial.sh DIR NAME SET [ENV...]: 1008 tokens of real text, per-step timers on the last 8
cd /srv/dev/projects/ds41-iq1m/main/work/$1; n=$2; set=$3; shift 3
EXTRA="VJ_IQ_SURVEY_SEC=100 $*" MRI=long bash run.sh $n 300 $PWD/ram_t1_decode --iq1m-ram $(ls /srv/ai/work/*iq1m/*00001-of*.gguf) $PWD/../t26/split26/use.place $PWD/../$set $PWD/../t26/in26/test-code.in $PWD/$n time layer
python3 -B ../trial.py $n
