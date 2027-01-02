#!/bin/bash
set -eu
while kill -0 4087281 2>/dev/null && ! grep -q ' pair65 PASS ' NOTES.md; do sleep 8; done
grep -q ' pair65 PASS ' NOTES.md
bash run65.sh tail64 gemv VJ_Q4_OLD_SET_TAIL=1 'Skip empty token octets in sibling projections of checks with 17 to 24 rows' set_tail
bash run65.sh out64 gemv VJ_Q4_OLD_OUT_TAIL=1 'Skip empty token octets in output projections of checks with 17 to 24 rows' out_tail
bash run65.sh profile64 '' '--chats 8 or 16' 'Profile multichat checks separately from plain batches at 12, 16, 24 and 32 rows'
