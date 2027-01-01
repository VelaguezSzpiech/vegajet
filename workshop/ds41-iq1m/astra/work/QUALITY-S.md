# IQ1_S quality on 6,396 tokens (survey) — status

Existing reference (plain M1/64-row path, `iq1s/work/qual.log` vs `iq1s/work/M_qnew.log`): S-M loss +0.10896 +- 0.00729 nats/token; top-1 vs IQ1_M 5722/6396 = 89.46%.

New prefill-flow survey (VJ_IQ_VERIFY_FLOW=1 6-row path, VJ_IQ_CARD_LIMIT_GIB=31.5 S315.place, TOP1 dump) pending card queue (`qualcode`, `qualprose`; log `cards/qualcode.log`, `cards/qualprose.log`). Needle 4k/8k pending (`needle*` jobs from `clprefill/work/in`).
