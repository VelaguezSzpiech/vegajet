#!/usr/bin/env bash
# usage: run_ref.sh --weights src|<dir of .npy>   (runs both variants: bf16-faithful and --fp32)
E=$(cd "$(dirname "$0")" && pwd); WT=src; [ "${1:-}" = "--weights" ] && WT=$2
python3 -I $E/ref_model.py --weights "$WT" && python3 -I $E/ref_model.py --weights "$WT" --fp32
# outputs: ref/{bf16,fp32}[_dirweights]/ref_trace_<tag>.json + *.npy ; ref/*/block_intermediates_<tag>.npz
