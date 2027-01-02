C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit; S=@spec8h; X=$C@site3
A=$P,$X@k4$M@exp$S,$X@k3$M@exp$S,$X@k2$M@exp$S,$X@k4$M$S,$P,$X@k4$M@exp@mri,$X@k3$M@exp@mri,$X@k2$M@exp@mri
cs=(--case en:$G/en.i32:192: --case code:$G/code.i32:192:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80)
