# q.sh NAME DOCS ARMS PAUSE SEC : one model load, every document under every keep list; all runs use the k83 placement on the cards
cd /srv/dev/projects/ds41-iq1m/noram/work; W=$PWD; rm -rf out/$1; mkdir -p out
a=; for x in ${3//,/ }; do a=$a,$x=$([ $x = full ] || echo $W/$x.place); done
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 40 ]; do sleep 2; done
VJ_DESC="Compares answer quality with and without rarely used experts, one token at a time, on ${2//,/ and }" VJ_LANE=noram ../../card.sh -c 0,1,2 -t 300 $1 -- env VJ_SURVEY_LOGITS=1 VJ_IQ_SCREEN=1 VJ_IQ_PAUSE_SEC=$4 VJ_IQ_SURVEY_SEC=$5 VJ_SURVEY_DOCS=$2 VJ_SURVEY_ARMS=${a#,} $W/ram_t1_decode2 --iq1m-ram /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $W/k83.place $W/../../iq1s/work/hs $W/in $W/out/$1 survey layer | tail -5
