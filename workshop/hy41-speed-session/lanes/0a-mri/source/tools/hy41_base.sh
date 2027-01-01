#!/bin/bash
# source tools/hy41_base.sh   The base arm of all lanes, gu64 included. This file reaches hy41/synth only after VERDICT PASS (proofs/synth-gu64/RULE.md).
O=/srv/dev-bulk/builds/hy41/synth/real26
BASE_ARM=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines@site@ahead@two
BASE_PACK=$O/pack-gu64.txt BASE_MOD=$O/mod BASE_ENGINE=$O/hy41_engine4 BASE_TABLE_COPY=/srv/ai/work/hy41-engram-half/layer1-prefix.bin
# Every arm of one load needs +gu64: the engine refuses arms with different weight orders.
