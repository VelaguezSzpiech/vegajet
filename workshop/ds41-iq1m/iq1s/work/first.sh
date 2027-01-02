# first.sh: start-up check without cards, then the first real tokens of S
cd /srv/dev/projects/ds41-iq1m/iq1s/work
M=$(ls $MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s/*00001-of-00005.gguf); T=$PWD/../../main/work/t26/in26/test-code.in
rm -rf first
VJ_IQ_MRI=long $PWD/ram_t1_decode --dry $M $PWD/place/s302.place $PWD/hs $T $PWD/first time layer || exit 1
EXTRA="VJ_IQ_SURVEY_SEC=100" MRI=long bash run.sh first 300 $PWD/ram_t1_decode --iq1m-ram $M $PWD/place/s302.place $PWD/hs $T $PWD/first time layer
