# ARMS
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64
F=@card@lines; K=@k4@many@attn@rsplit@exp@share@few@onelist@relay@pair@rmc@walk@once@rmq@ktrips@query@last@trips@in16@gate1@trips2@soon@spec8h@copy@ram
N=$C$F@site4$K; A=$N,$C+engram3$F@site5$K,$N
cs=(--case code:$G/code.i32:176: --case en:$G/en.i32:64:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 1500)
L_=$O/pack-base137.txt,$O/pack-krow16.txt,$O/pack-krow-sp.txt,$O/pack-krow-attn.txt,$O/pack-krow-en3.txt
# END
