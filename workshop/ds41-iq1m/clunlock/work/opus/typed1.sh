#!/bin/bash
# typed1.sh: the one-card probe of proof iq1-down-rows-typed (three Down formats, task table in card and in host memory)
O=/srv/dev/projects/ds41-iq1m/clunlock/work/opus; cd /srv/dev/projects/ds41-iq1m/clunlock/src
VJ_LANE=clunlock ../../card.sh -p iq1-down-rows-typed -t 120 -d "${D:-Compares the new and the old matrix kernel for three weight formats with six prompt rows, with the job table in card memory and in main memory.}" typed1 -- $O/card2 $O/card2mod 20 $O/fix/L4.bin $O/fix/L11.bin $O/fix/L10.bin $O/fix/L26.bin $O/fix/L38.bin -- $(cat $O/arms2.txt) 2>&1 | tail -n 150
