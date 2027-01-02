D=/srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m; timeout 90 bash -c "while :; do nice -n19 cat $D/*0000[34]-of*.gguf > /dev/null; done" & L=$!; trap 'pkill -P $L; kill $L 2>/dev/null' EXIT
for o in 1 0 1 0; do echo "== driver-owned GiB $o"; VJ_RAM_OWNED_GIB=$o LOCK=0 ./diag4 2>&1 | grep -vE 'AllReduce|T0'; done
