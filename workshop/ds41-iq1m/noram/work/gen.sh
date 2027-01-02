# continues until all 60 answers exist; one card run is at most 300 s
cd /srv/dev/projects/ds41-iq1m/noram/work; W=$PWD; mkdir -p answers
for i in 1 2 3 4 5 6 7 8; do [ $(ls answers/*.ids 2>/dev/null | wc -l) = 60 ] && break
q=/dev/shm/noram_q.$$ a=/dev/shm/noram_r.$$; mkfifo $q $a; rm -rf out/g$i
OMP_NUM_THREADS=2 $MNT/coding/opt/venvs/rocm-kl-lora/bin/python -B ../../draft/engram.py $q $a > engram.$i.log 2>&1 & h=$!
until [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -ge 40 ]; do sleep 2; done
VJ_DESC="Part $i: answers 60 small coding and maths problems to see if dropping rarely used experts costs correct answers" VJ_LANE=noram ../../card.sh -c 0,1,2 -t 300 g-$i.$(date +%H%M%S) -- env VJ_IQ_SCREEN=1 VJ_GEN_JOBS=$W/jobs.txt VJ_GEN_DIR=$W/answers VJ_GEN_REQ=$q VJ_GEN_ROWS=$a VJ_GEN_SEC=170 VJ_GEN_PAUSE=2 VJ_GEN_MAX=420 $W/ram_t1_gen --iq1m-ram /srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf $W/k83.place $W/../../iq1s/work/hs $W/in/text.in $W/out/g$i time layer | tail -4
kill $h 2>/dev/null; rm -f $q $a; done; ls answers/*.ids | wc -l
