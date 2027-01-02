W=$(ls /srv/ai/work/*iq1m/*00001-of*.gguf)
export EXTRA="VJ_IQ_SURVEY_SEC=450"
bash run.sh qnew 560 $PWD/ram_t1_decode --iq1m-ram $W $PWD/split26/use.place $PWD/../hs25 $PWD/in26 $PWD/qnew26 survey layer-paired
bash run.sh qnew2 560 $PWD/ram_t1_decode --iq1m-ram $W $PWD/split26/use.place $PWD/../hs25 $PWD/in26 $PWD/qnew226 survey layer-paired
bash run.sh qold 560 $PWD/ram_t1_decode --iq1m-ram $W $PWD/../t22/split22/use.place $PWD/../hs25 $PWD/in26 $PWD/qold26 survey layer-paired
