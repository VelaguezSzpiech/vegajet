#!/bin/bash
# refrun.sh OUTDIR N_UBATCH CASE...   one reference text through heavy.sh (LONG=1: slot 1 only), saved after every position, goes on where it stopped. HY_KNOWN=OLD.hyg:N see the tool.
export HY_NAMES=result_norm,kv_cmpr,k_pe HY_LAYERS=25,29,33,37,41 HY_NO_LOGITS=1 HY_EXACT=1 HY_SAVE=${SAVE-1}; [ -n "$HY_SAVE" ] || unset HY_SAVE
d=$1 u=$2; shift 2; export LONG=1; exec /srv/dev/projects/hy41-flash/heavy.sh choom -n 900 -- nice -n 19 /srv/dev-bulk/builds/hy41/ffn/refres/hy41_ref_resume /srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf $d 512 $u 4 "$@"
