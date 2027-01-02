#!/bin/bash
# Detached runner for the incremental RAZOR scorer. Start:  tmux new-session -d -s ds41score -c "$PWD" ./run_watch.sh
# Monitor:  tmux attach -t ds41score   |   tail -f rolling_score.log   |   cat watch.out
# Stop:     tmux kill-session -t ds41score
set -u
cd "$(dirname "$0")" || exit 1
export PY=/srv/dev/opt/venvs/ds41-ref/bin/python
exec nice -n 10 "$PY" -u rolling_score_ds41.py --watch --interval 300 --readers 4 --window 8 \
  >> watch.out 2>> watch.err
