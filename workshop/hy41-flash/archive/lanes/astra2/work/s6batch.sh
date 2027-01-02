#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1
if [ "$1" = locked ]; then
 shift
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card,sys;sys.exit(75 if card.cards_busy() else 0)'
 exec bash s6score.sh "$@"
fi
while :; do
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card; card.wait_for_cards()'
 if ../../heavy.sh bash s6batch.sh locked "$@"; then exit 0; else rc=$?; fi
 [[ $rc == 75 ]] || exit "$rc"
done
