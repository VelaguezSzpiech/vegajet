# One run: remove the rarest 8 %, or lower the selection key of experts outside the cards by 0.03 / 0.1 / 0.3. full and k83 come from N1.
cd /srv/dev/projects/ds41-iq1m/noram/work; W=$PWD; [ -e cards/X1.log ] && exit 0; mkdir -p out/X1
A=p8=$W/p8.place,t03=$W/k83.place+p0.03,t10=$W/k83.place+p0.1,t30=$W/k83.place+p0.3
C="env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_SCREEN=1 VJ_LOSSY_SEC=100 VJ_IQ_PAUSE_SEC=1 VJ_SURVEY_DOCS=ref-code,ref-multi_turn_chat VJ_SURVEY_ARMS=$A $W/mix /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $W/k83.place $W/hs_q8 $W/in $W/out/X1"
if [ "$1" = dry ]; then VJ_LOSSY_DRY=1 $C; exit; fi
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 40 ]; do sleep 2; done
VJ_DESC="Compares removing the rarest 8 percent of experts with preferring experts already on the cards: quality and RAM fetches on code and chat" VJ_LANE=noram TAIL=6 ../../card.sh -c 0,1,2 -t 300 X1 -- $C
