cd /srv/dev/projects/ds41-iq1m/main/work/t65; W=$PWD; I=/srv/dev/projects/ds41-iq1m/iq1s/work; M=$(ls /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*IQ1_S-00001-of-00005.gguf)
export EXTRA="VJ_IQ_SURVEY_SEC=100 VJ_IQ_LIST=1 VJ_IQ_QUERY=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1 VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1 VJ_IQ_EIGHT=1 VJ_IQ_FULL_GU=1 VJ_IQ_BF64=1" MRI=long
for r in b1:sB t1:sT b2:sB t2:sT; do n=${r%%:*}; bash run.sh $n 300 $I/ram_t1_decode --iq1m-ram $M $I/place/S302.place $W/${r##*:} $W/../t26/in26/test-code.in $W/$n time layer; python3 -B ../trial.py $n | cut -c1-600; grep -E 'STOPPED|peak' $n.log; sleep 12; done
python3 - <<'P'
import numpy as np
L={n:np.fromfile(f'{n}/logits.f32',dtype=np.float32).reshape(-1,129280) for n in('b1','t1','b2','t2')}
for n in('t1','b2','t2'): print(n,'same top',int((L['b1'].argmax(1)==L[n].argmax(1)).sum()),'of',len(L['b1']),'max diff %.3g'%abs(L['b1']-L[n]).max())
P
