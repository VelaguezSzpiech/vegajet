D=/srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m; timeout 75 nice -n19 cat $D/*0000[34]-of*.gguf $D/*0000[34]-of*.gguf > /dev/null & 
grep MemAvail /proc/meminfo; time GIB=31 LOCK=0 ./diag5 2>&1 | grep -vE 'AllReduce|T0'; grep -E 'MemAvail|SwapFree|SwapTotal' /proc/meminfo; kill %1 2>/dev/null; wait
