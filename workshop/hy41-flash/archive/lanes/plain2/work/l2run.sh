#!/bin/bash
# l2run.sh NAME first|trace   Cold/warm number for the L2 preload (loop: S3). first: one step and five steps, every arm against the base. trace: stamps of 20 steps from position 8, all four arms.
R=/srv/dev/projects/hy41-flash; T=/srv/dev-bulk/builds/hy41/plain2/l2test; S=/srv/dev-bulk/builds/hy41/synth/real26; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs; G=$R/ref/work/golden; n=$1
D=/srv/dev-bulk/builds/hy41/plain2/dumps/$n; mkdir -p $D; (cd $T/mod && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || exit 3
B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2@card@lines@site; L=$S/pack-lin.txt
case $2 in
first) c=(--arm $B,$B@l2test,$B@l2test1,$B@l2test2 --case one:zeros=1:0: --case few:zeros=1:5:); d="Checks that a reading test in front of three programs changes no result of the model";;
trace) c=(--arm $B,$B@l2test,$B@l2test1,$B@l2test2 --stamp t:8:20 --case one:zeros=1:0: --case t:$G/en.i32:0:); d="Measures how much faster three programs of one word get when their data already lies in the fast memory of the card";;
*) echo "l2run.sh NAME first|trace"; exit 2;; esac
exec $R/card.sh -d "$d" -m trace -c 0,1,2 -t 150 $n -- sh -c 'uptime; exec "$@"' sh env VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 $R/memguard.sh 20 $T/hy41_engine --model $W/Hy4.1-flash-IQ3_S-00001-of-00002.gguf --table $W/Hy4.1-flash-IQ3_S-00002-of-00002.gguf \
  --mod $T/mod --context 2048 --router-bf16 --out $D --code-list $L "${c[@]}"
