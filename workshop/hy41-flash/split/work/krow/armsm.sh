C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines
P=$C@site@ahead@two
M=@many@attn@rsplit; S=@spec8h; X=$C@site3
F=@exp@share@few@onelist@relay@pair@rmc@walk@once@rmq@ktrips; E=$S@copy@ram; T=@ahead@two@ram@mix@query; B0=${C%%@*}; EN=$B0+downsl+engram2@card@lines
U=$EN@site2$T@last@trips@gate1@core2@trips2; V=$EN@site3$T@last@trips@in16@gate1@core2@trips2; I=$C@site4@k4$M$F@query@last@trips@in16@gate1; K=$C@site5@k4$M$F@query@last@trips@in16@gate1@core2@trips2; A=$C@site$T@last@trips,$I$E,$K$E,$U,$V
cs=(--case en:$G/en.i32:192: --case code:$G/code.i32:192:)
D=(--draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 1500)
