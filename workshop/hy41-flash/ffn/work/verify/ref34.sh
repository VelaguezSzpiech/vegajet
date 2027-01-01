#!/bin/bash
# ref34.sh   exact CPU reference of two more texts (tool call; German) for the accepted drafts: 200 greedy tokens each, own output folder, killed first when memory is short.
export HY_NAMES=result_norm,kv_cmpr,k_pe HY_LAYERS=25,29,33,37,41 HY_NO_LOGITS=1 HY_EXACT=1
exec systemd-run --user --scope -q --collect --unit=hy41-ffn-ref34 --slice=hy41.slice -p MemoryMax=600M -p MemorySwapMax=0 -p MemoryHigh=500M choom -n 900 -- nice -n 19 ionice -c3 taskset -c 0-8,12-20 \
 /srv/dev-bulk/builds/hy41/ref/bin/hy41_ref_dump /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf /srv/dev-bulk/builds/hy41/ffn/golden 512 64 4 draft_tool:/srv/dev/projects/hy41-flash/ref/work/golden/tool.i32:200:all draft_de:/srv/dev/projects/hy41-flash/ref/work/golden/de.i32:200:all > /srv/dev-bulk/builds/hy41/ffn/golden/ref34.log 2>&1
