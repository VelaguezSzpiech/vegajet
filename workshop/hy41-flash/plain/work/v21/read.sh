#!/bin/bash
# read.sh PROMPT.i32 NAME [--same8|--exact64]   Hy4.1 Flash, engine_v21: reads the prompt on the three cards, prints the speed and the next 8 tokens (token numbers).
# read.sh PROMPT.i32 --dry                       only the checks on the CPU, no card
# PROMPT.i32: token numbers, 32 bits each, little endian, at most 2040 (2048 with the 8 new ones). Runs through card.sh (queue, heat guard, log in LANE/work/cards/NAME.log, lane from VJ_LANE, else prefill).
set -euo pipefail; O=$(cd "$(dirname "$0")" && pwd); R=/srv/dev/projects/hy41-flash; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S
[ $# -ge 2 ] && [ $# -le 3 ] && [ -s "$1" ] || { sed -n 2,4p "$0"; exit 2; }; p=$(realpath "$1"); n=$2; way=${3:-}; [[ $way =~ ^(|--same8|--exact64)$ ]] || { echo "ways back: --same8 or --exact64"; exit 2; }
[ $(( $(stat -c %s "$p") % 4 )) = 0 ] || { echo "$p is no list of 32-bit token numbers"; exit 2; }; (cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "release folder changed"; exit 3; }
A=(--model $M-00001-of-00002.gguf --table $M-00002-of-00002.gguf --mod $O/mod --context 2048 --batch 64 --allow-large-batch --decode-after 8 --case "prompt:$p" $way)
[ "$n" != --dry ] || exec $R/light.sh timeout 300 $O/hy41_prefill_engine --dry "${A[@]}"
[[ $n =~ ^[a-z0-9-]+$ ]] || { echo "name: a-z 0-9 -"; exit 2; }; L=$R/${VJ_LANE:=prefill}/work/cards/$n.log; export VJ_LANE; [ ! -e $L ] || { echo "$n exists already"; exit 2; }; rc=0
$R/card.sh -c 0,1,2 -t 120 -m load -d "Hy4.1 release version 21: reads one prompt and writes the next eight tokens" $n -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
[ ! -e $L ] || grep -E '^(READ|NEXT)|FATAL' $L || true; [ $rc = 0 ] || echo "rc=$rc: do not use the output"; exit $rc
