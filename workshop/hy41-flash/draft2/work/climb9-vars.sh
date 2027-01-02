# climb9-vars.sh   everything the card run and the CPU replay share: arms, texts, options. O = bundle, R = project
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden
C=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines; H=${C%%@*}; M=@many@attn@rsplit
F=@exp@share@few@onelist@relay@pair@rmc@walk; G2=@once@rmq@ktrips; KO=@k4$M$F$G2@query@last@trips@in16@gate1
. $R/decode3/work/verify/climb8-arms.sh; . $R/draft2/work/climb9-arms.sh
ENG=(--model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf --table-copy /srv/ai/work/hy41-engram-half/layer1-prefix.bin --mod $O/mod --context 2048 --router-bf16
  --code-list $O/one-base.txt,$O/k-attn.txt,$O/k-en3.txt,$O/k-walk.txt,$O/k-en3-rt.txt,$O/k-exp.txt,$O/k-one.txt
  --draft /srv/ai/work/hy4.1-flash-dfly2.1/model-00132-of-00132.safetensors --draft-q8 /srv/ai/work/hy41-draft-q8/dfly2.1-q8_0.safetensors --spec-conf 0.80 --rest 4000 --arm $A9
  --case code:$G/code.i32:240: --case en:$G/en.i32:240: --case de:$G/de.i32:160: --case tool:$G/tool.i32:160:)
