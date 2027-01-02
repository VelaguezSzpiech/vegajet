# capture.sh: S answers 16 prompts greedily; saves what both draft models read
cd /srv/dev/projects/ds41-iq1m/iq1s/work; rm -rf capout /dev/shm/capq /dev/shm/capr; mkfifo /dev/shm/capq /dev/shm/capr
OMP_NUM_THREADS=2 $MNT/coding/opt/venvs/rocm-kl-lora/bin/python -B ../../draft/engram.py /dev/shm/capq /dev/shm/capr > engram.log 2>&1 & h=$!
M=$(ls $MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s/*00001-of-00005.gguf)
EXTRA="CAP_REQ=/dev/shm/capq CAP_ROWS=/dev/shm/capr CAP_GEN=160 CAP_PAUSE=6 CAP_PROMPTS=$PWD/../../draft/prompts.txt CAP_DIR=$PWD/caps" bash run.sh cap1 420 $PWD/cap --iq1m-ram $M $PWD/place/s302.place $PWD/hs $PWD/t1.in $PWD/capout time both22
kill $h 2>/dev/null; rm -f /dev/shm/capq /dev/shm/capr; grep -E 'MEASURED cap|FAILED|STOPPED|peak|complete' cap1.log | cut -c1-160; ls caps | wc -l
