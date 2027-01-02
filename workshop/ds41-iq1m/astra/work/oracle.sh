#!/bin/bash
set -euo pipefail
W=(/srv/ai/work/*iq1m)
E=$MNT/ai-active/models-engram/deepseek-v4.1-flash-1214
C=/srv/dev-bulk/vj-ds41-swarm/s3_lanes_hi/s3_astra_hi_reap_real_saliency/real
if [ ! -f "$W/VERIFIED" ] || compgen -G "$W/*.aria2" >/dev/null; then echo 'not VERIFIED or downloading' >&2; exit 1; fi
case $1 in
  calib) bash py14 ../src/tools/ram_t1.py "$W" decode.so "$E" oracle --calib "$C" --layer "$2";;
  next) bash py14 ../src/tools/ram_t1.py "$W" decode.so "$E" oracle --layers "${2:-4}";;
  dry) nice -n19 ./t1-t1 --dry "$W"/*00001-of*.gguf h275.place ../../main/work/kv/hs t1.in card1 1;;
  *) exit 2;;
esac
