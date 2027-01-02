#!/bin/bash
# all probes on the CPU emulator, one after the other
cd $(dirname $(readlink -f $0)); for p in ${*:-out window sparse index}; do echo "== $p"; ./emu.sh $p SMALL=1 PART=0 2>&1 | grep -vE 'MEASURED|COST' | tail -${LINES_MAX:-25} | cut -c1-230; done; echo ENDED
