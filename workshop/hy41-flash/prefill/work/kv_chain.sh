#!/bin/bash
# kv_chain.sh   layers behind kv_a when it is summed in 12 pieces of 256 instead of 24 of 128 (as the new dense products do), in the emulator. Limits unchanged. First column 128 = today, for comparison.
cd /srv/dev/projects/hy41-flash/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/local; G=/srv/dev/projects/hy41-flash/ref/work/golden; export OUT=flow6
./local.sh build 2>&1 | grep -E 'error|built'; [ -x $O/flow6 ] || exit 1
export MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf PICK=0,1,9,17,20,36,41
for t in code; do for k in 128 256; do echo "== real $t 128 rows, kv_a pieces of $k"; KV_CHUNK=$k TEXT=$G/$t.i32 BASE=$O/base-$t.bin ./local.sh 128 31 || echo "rc=$?"; done; done; echo "DONE kv"
