#!/bin/bash
# idxcut_probe.sh NAME : ONE one-card run on card 0, selection of the three cuts of the index and their merge, today against new: every pick, block list and handed-over key,
# then us per pass old, new, old, new, old in one load (the three cuts run one after the other here, in the engine side by side on three cards). About 15 s of card time (ESTIMATE).
W=/srv/dev/projects/ds41-iq1m/clctx/work; cd $W/../src; M=$W/mod/${MOD:-r5}
python3 $W/tidy/tests/address_halves_check.py $M/vj_ds41_iq1m_idx_*.hsaco || exit 1
exec /srv/dev/projects/ds41-iq1m/card.sh -c 0 -t 120 -p idxscan,idxcut -d "Checks a shorter way to pick the best search hits in very long texts against the present one: every pick, and time, on one card" "$1" -- \
 env REPS=${REPS:-300} $W/idx/cut_card $M/vj_ds41_iq1m_wave_score_m6.hsaco $M/vj_ds41_iq1m_cut_merge.hsaco $M/vj_ds41_iq1m_idx_scan.hsaco $M/vj_ds41_iq1m_idx_cut.hsaco \
 1,523928,2,0 3,523928,2,0 6,523928,2,0 1,523928,1,0 6,523928,1,0 6,131069,2,1 2,393300,2,4
