#!/bin/bash
# idxscan_probe.sh NAME : ONE one-card run on card 0, index kernels old against new: every score and pick, then us per pass old, new, old, new, old in one load.
# s = scan of one card's keys (1M: 174,592 and 349,184), l = a late layer with its selection (narrow and wide spread of the scales). About 25 s of card time (ESTIMATE).
W=/srv/dev/projects/ds41-iq1m/clctx/work; cd $W/../src; I=$W/idx; M=$W/mod/${MOD:-r5}
python3 $W/tidy/tests/address_halves_check.py $M/vj_ds41_iq1m_idx_*.hsaco || exit 1
exec /srv/dev/projects/ds41-iq1m/card.sh -c 0 -t 120 -p idxscan -d "Checks faster search kernels for very long texts against the present ones: every score and every pick, and time per launch, on one card" "$1" -- \
 bash -c 'for s in 3 9; do SPREAD=$s REPS=${REPS:-300} "$@" $( [[ $s == 3 ]] && echo s,1,174592 s,3,174592 s,6,174592 s,1,349184 s,6,349184 ) l,1,174592 l,3,174592 l,6,174592 || exit 1; done' probe \
 $I/scan_card $M/vj_ds41_iq1m_wave_score_m6.hsaco $M/vj_ds41_iq1m_radix.hsaco $M/vj_ds41_iq1m_compact.hsaco $M/vj_ds41_iq1m_idx_scan.hsaco
