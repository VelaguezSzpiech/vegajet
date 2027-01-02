# speed.sh NAME [ENV...]: 1008 tokens, timers on the last 8, options as in M's best run
cd /srv/dev/projects/ds41-iq1m/iq1s/work; n=$1; shift; rm -rf $n
M=$(ls $MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s/*00001-of-00005.gguf)
EXTRA="VJ_IQ_SURVEY_SEC=100 VJ_IQ_LIST=1 VJ_IQ_QUERY=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1 $*" MRI=long bash run.sh $n 300 $PWD/ram_t1_decode --iq1m-ram $M $PWD/place/${PLACE:-s302}.place $PWD/hs $PWD/../../main/work/t26/in26/test-code.in $PWD/$n time layer
python3 -B ../../main/work/trial.py $n | cut -c1-600
python3 -c "
import numpy as np;a,b=[np.fromfile(d+'/logits.f32',dtype=np.float32).reshape(-1,129280) for d in('first','$n')]
print('against the plain run: same top token',int((a.argmax(1)==b.argmax(1)).sum()),'of',len(a),'largest logit difference %.4g'%abs(a-b).max())"
