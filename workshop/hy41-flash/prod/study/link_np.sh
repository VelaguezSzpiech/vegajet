#!/bin/bash
# link_np.sh   decode-only program with the CPU stand-in
O=/srv/dev-bulk/builds/hy41/prod; g++ $O/obj/noprompt.o $O/obj/hsaco_gate.o $O/obj/grid_planner.o /srv/dev-bulk/builds/hy41/prefill/lists/after/gguf.o /srv/dev-bulk/builds/hy41/prefill/order/kfd.o -lpthread -ldl -o $O/replay_np
