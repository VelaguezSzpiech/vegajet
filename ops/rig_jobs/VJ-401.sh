#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# VJ-401 — two-node RoCEv2 allreduce gate: 4 KiB allreduce < 6 us per step, both directions.
#
# What runs where: rank 0 (the listener) is the job below, on the rig host. Rank 1 runs on the
# second host with the same binary (the two hosts are joined by the RoCE link, not by this queue):
#
#   ./build/vj_roce_ar_bench --peer <rank0-roce-ip>:18515 --device <rdma-dev> --bytes 4096 \
#                            --iters 20000
#
# Pass criterion (both jobs, checked after the queue returns):
#   * the rig_queue JSON line for the job has rc=0;
#   * rank 0 printed `PASS 2-node allreduce over RDMA WRITE`;
#   * the same run printed avg_us < 6.0 for --bytes 4096 (the gate this task exists for);
#   * `retries` never shows up as a non-zero counter and no run needs a rerun to pass (a PFC/ECN
#     storm would show as p99 spread far above p50, so keep the whole line in the log).
#
# Preconditions: two hosts with RoCEv2-capable NICs, same path MTU, ports up (`rdma link show`).
# The CPU half of this task (transport, verbs interface, refusal paths) is proven by
# test_transport_roce and does not need the rig.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
BIN=${VEGAJET_BIN:-$REPO/build}
OUT=${RIG_RESULTS_DIR:-$REPO/rig-results/vj401}
PORT=${VJ401_PORT:-18515}
DEVICE=${VJ401_DEVICE:-}
BYTES=${VJ401_BYTES:-4096}
ITERS=${VJ401_ITERS:-20000}

mkdir -p "$OUT"
cd "$REPO"

# Job A: rank 0 (listener). Needs a RoCE NIC: pass criterion avg_us < 6.0 at 4 KiB.
tools/rig_queue.sh --cards 0 --priority 2 --timeout 3600 --label VJ-401-roce-ar -- \
  sh -c "'$BIN/vj_roce_ar_bench' --listen --port '$PORT' ${DEVICE:+--device '$DEVICE'} \
         --bytes '$BYTES' --iters '$ITERS' > '$OUT/allreduce-rank0.txt' 2>&1; \
         cat '$OUT/allreduce-rank0.txt'"

# Job B: soft-RoCE smoke, only where a `rxe` port already exists (its creation needs root, which
# this lane never does). No 6 us gate: a software HCA is two orders of magnitude slower; this job
# proves the real verbs path end to end, not the performance.
tools/rig_queue.sh --cards 0 --priority 3 --timeout 1800 --label VJ-401-soft-roce -- \
  sh -c "ls /sys/class/infiniband | grep -q rxe || { echo 'SKIP no rxe port (hw:roce-nics)'; exit 77; }; \
         '$BIN/vj_roce_ar_bench' --fake >/dev/null 2>&1; \
         '$BIN/vj_roce_ar_bench' --listen --port '$((PORT + 1))' --device rxe0 \
           --bytes 1024 --iters 2000 > '$OUT/soft-roce-rank0.txt' 2>&1 & \
         sleep 1; \
         '$BIN/vj_roce_ar_bench' --peer 127.0.0.1:'$((PORT + 1))' --device rxe0 \
           --bytes 1024 --iters 2000 > '$OUT/soft-roce-rank1.txt' 2>&1; \
         wait; cat '$OUT/soft-roce-rank0.txt' '$OUT/soft-roce-rank1.txt' | grep -E 'PASS|avg_us'"
