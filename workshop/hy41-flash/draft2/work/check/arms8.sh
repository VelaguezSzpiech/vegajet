C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two; S=@many@attn@spec
A=$P,$C@site3@k4$S,$C@site3@k4@many@attn@rsplit@spec,$C@site3@k4@many@attn@rsplit@exp@spec,$P,$C@site3@k4@many@attn@rsplit@exp
cs=(--case en:$G/en.i32:96:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.45)
