# lossy.sh NAME DOCS ARMS SEC [W4]: arms are full,k83,q8,k83q8; W4=attn|all adds the 4-bit rounding to the whole load
cd /srv/dev/projects/ds41-iq1m/noram/work; W=$PWD; [ -e cards/$1.log ] && exit 0; mkdir -p out/$1; s=${5:+w4$5}; a=
for x in ${3//,/ }; do k=${x%q8}; k=${k%fullb}; k=${k%full}; q=; [[ $x = *q8 ]] && q=+q8; a=$a,$x$s=${k:+$W/$k.place}$q; done
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 40 ] && [ $(df --output=avail -BG $W | tail -1 | tr -dc 0-9) -ge 30 ]; do sleep 2; done
case $1 in
N1) d="Checks how much answer quality code and chat text lose when rarely used experts are dropped or expert maths is rounded";;
N2) d="Checks how much answer quality technical text and prose lose when rarely used experts are dropped or expert maths is rounded";;
N3) d="Checks how much quality is lost when attention weights are rounded to 4 bits, alone and combined with the other savings";;
N4) d="Checks how much quality is lost when all savings are combined and the shared experts are rounded to 4 bits as well";;
N5) d="Checks how much answer quality is lost when expert maths is rounded to 8 bits; repeats an earlier try where the rounding was not active";;
*) echo "add a description for $1"; exit 2;; esac
VJ_DESC="$d" VJ_LANE=noram TAIL=6 ../../card.sh -c 0,1,2 -t 300 $1 -- env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_SCREEN=1 ${5:+VJ_IQ_FAKE_W4=$5} VJ_LOSSY_SEC=$4 VJ_IQ_PAUSE_SEC=1 VJ_SURVEY_DOCS=$2 VJ_SURVEY_ARMS=${a#,} $W/lossy /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $W/k83.place $W/hs_q8 $W/in $W/out/$1
