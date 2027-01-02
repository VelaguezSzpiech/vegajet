#!/bin/bash
set -eu
gpuq verify
prefix=/srv/ai/work/m5n-250k/$(basename "$(tail -1 ../wave/fixture.sha256|awk '{print $NF}')")
exec ./vj_m5n_engine --gguf /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4 --devices 0,1,2 --shortlist 262144 --serve --spec mtp --prompt-cache 6144 --share-prefix --retain-two --snapshot "$prefix" --draft-map ../wave/freq64.ids --lanes 8 --no-ahead
