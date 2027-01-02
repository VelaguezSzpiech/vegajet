# card8.sh: the 8 reference tokens on the cards, then compare with the CPU reference and its noise runs
cd /srv/dev/projects/ds41-iq1m/iq1s/work; rm -rf card8
D=$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s
bash run.sh card8 200 $PWD/ram_t1_decode --iq1m-ram $D/*00001-of-00005.gguf $PWD/place/s302.place $PWD/hs $PWD/t1.in $PWD/card8 all layer || exit 1
bash ../../astra/work/py14 ../src/tools/ram_t1_compare.py compare cpu/base card8 --noise cpu/n1 cpu/n2 cpu/n3 --gguf $D --lib cpu/decode.so > card8.cmp 2>&1; tail -6 card8.cmp | cut -c1-900
