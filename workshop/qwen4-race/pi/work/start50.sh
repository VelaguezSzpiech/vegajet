#!/bin/bash
set -e
bash step50.sh hc850 hc_ple hc_quartet8 QUARTET8 'q4: issue prefill mixer gates in quartets before masking lanes'
bash step50.sh up850 moe_grp up16_q UP16 'q4: share grouped prefill input across sixteen gate/up pairs'
bash step50.sh dn850 moe_grp check_dn_q PREFILL_DN 'q4: use single-pass expert down for prefill tasks on TP shards'
bash step50.sh gdn850 lin_attn gdn_lanes GDN_LANES 'q4: precompute recurrent gates across wave lanes before prefill'
