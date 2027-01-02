C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit; S=@spec8h; X=$C@site3
F=@exp@share@few@onelist@relay@pair@rmc@walk; E=$S@copy@ram; Q=$C@site@ahead@two@ram@mix@query@last@trips; Z=$C@site2@k4$M$F; N=$C@site3@k4$M$F@once@rmq@ktrips@query@last@trips@gate1; I=$C@site4@k4$M$F@once@rmq@ktrips@query@last@trips@in16@gate1; RAW=$C@site5@ahead@two@ram@mix@query@last@trips@in16; A=$Q,$Z$E,$N$E,$I$E
cs=(--case en:$G/en.i32:192: --case code:$G/code.i32:192:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 1500)
