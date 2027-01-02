D=/srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m; ( while :; do nice -n19 cat $D/*0000[34]-of*.gguf > /dev/null; done ) & L=$!; trap 'pkill -P $L; kill $L' EXIT
for l in 0 1 2 0 1; do LOCK=$l ./diag3 2>&1 | grep -vE 'RAM startup|AllReduce|T0'; done
