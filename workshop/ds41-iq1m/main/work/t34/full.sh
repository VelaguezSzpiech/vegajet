W=$(ls /srv/ai/work/*iq1m/*00001-of*.gguf)
EXTRA="VJ_IQ_SURVEY_SEC=600 VJ_IQ_PAUSE_SEC=40 VJ_IQ_RADIX=1 VJ_IQ_COMPACT=1 VJ_IQ_INDEX_TP=1" bash run.sh full 850 $PWD/ram_t1_decode --iq1m-ram $W $PWD/../t26/split26/use.place $PWD/../hs34 $PWD/../t26/in26 $PWD/full34 survey layer-paired
grep -E 'STOPPED|peak|FAILED|complete|evicted' full.log | cut -c1-160; python3 q.py prev full; python3 sp.py full.log
