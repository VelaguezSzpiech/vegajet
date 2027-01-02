cd /srv/dev/projects/ds41-iq1m/main/work/t63; W=$PWD; I=/srv/dev/projects/ds41-iq1m/iq1s/work; M=$(ls $MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s/*00001-of-00005.gguf)
export EXTRA="VJ_IQ_SURVEY_SEC=100 VJ_IQ_LIST=1 VJ_IQ_QUERY=1 VJ_IQ_SHORT_WAVE=1 VJ_IQ_STREAMS=1 VJ_IQ_DIRECT=1 VJ_IQ_CRITICAL=1 VJ_IQ_SCREEN=1 VJ_IQ_EIGHT=1 VJ_IQ_FULL_GU=1 VJ_IQ_BF64=1" MRI=long
for r in a1:sA g1:sG d1:sD a2:sA; do n=${r%%:*}; bash run.sh $n 300 $I/ram_t1_decode --iq1m-ram $M $I/place/S302.place $W/${r##*:} $W/../t26/in26/test-code.in $W/$n time layer; python3 -B ../trial.py $n | cut -c1-600; grep -E 'STOPPED|peak' $n.log; sleep 12; done
python3 - <<'P'
import numpy as np
L={n:np.fromfile(f'{n}/logits.f32',dtype=np.float32).reshape(-1,129280) for n in('a1','g1','d1','a2')}
for n in('g1','d1','a2'): print(n,'same top',int((L['a1'].argmax(1)==L[n].argmax(1)).sum()),'of',len(L['a1']),'max diff %.3g'%abs(L['a1']-L[n]).max())
P
