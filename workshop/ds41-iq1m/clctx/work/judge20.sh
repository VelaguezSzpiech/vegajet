#!/bin/bash
# judge20.sh --cpu|NAME BUILD : opens the lock of tile64.sh honestly. Loads the model, puts back the kept float state of n20k (read by build long8), judges it with the
# limits of BUILD and asks the four needles, first from the 64-row state (control), then from the tile state. Reads no tile. The program itself writes the .done
# file, and only after "MEASURED STATE ... PASS"; "4 4" in it is what tile64.sh asks for. More than 150 s of work: VJ_BATCH=0.
cd "$(dirname "$0")"; ST=/srv/dev-bulk/vj-ds41-swarm/clctx-state; [[ -s $ST/tile-long8-n20k.fa-0.state ]] || { echo "kept state is gone"; exit 2; }
[[ ! -e $ST/tile-long8-n20k.fa-0.done ]] || { echo "already judged: $(cat $ST/tile-long8-n20k.fa-0.done)"; exit 2; }
export STATE=long8 VJ_DESC="${VJ_DESC:-Judges the kept 20,480-word prompt state with the approved limits and asks its four hidden facts}" VJ_WHY="${VJ_WHY:-exact: kept state of the prompt tiles against the 64-row path and four needles with answers fixed before, no speed claim}"
exec ./tile20.sh "$1" "$2" n20k fa:0
