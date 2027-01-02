#!/bin/bash
# 10 s without a card program before the next one starts (3 s until 2026-12-25 11:52: two faults came exactly 3 s after the previous program). Card hangs of 12-25 with a page
# fault (02:09, 04:05, 11:10, 11:50) hit a fresh process on card 0 after the previous one had ended: the command processor could not read a queue page that was mapped.
# Suspected, not proven: stale address translation. Likely cure: VJ_VA_SLIDE (clprefill/work/VA-SLIDE.md).
export VJ_VA_SLIDE="${VJ_VA_SLIDE:-1}"   # exact in run slide2 (11:56); programs without the code ignore it
sleep "${VJ_SETTLE:-10}"; exec "$@"
