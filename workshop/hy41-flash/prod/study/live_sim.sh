#!/bin/bash
# live_sim.sh PORT CTX   the real server in front of the CPU stand-in of the cards (weights are zeros: it always writes token 0)
O=/srv/dev-bulk/builds/hy41/prod; export TMPDIR=$O/tmp VJ_HY41_RAM_MAP=1 VJ_HY41_EARLY_CHECK=1 LAUNCH_LOG=$O/tmp/l SLIDE_K=66 CWSR=20930560 MODINDEX=$O/index_all.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1
exec /srv/dev/projects/hy41-flash/heavy.sh timeout ${LIMIT:-280} python3 $O/live/hy41_serve.py --port $1 --ctx $2 --engine $O/replay_all --stock
