#!/bin/bash
# link.sh   the real and the stand-in programs from the objects
O=/srv/dev-bulk/builds/hy41/prod; cd $O; core="obj/gguf_reader.o obj/kfd_runtime.o obj/hsaco_bundle.o obj/hsaco_gate.o obj/gpu_select.o obj/host_preflight.o obj/grid_planner.o obj/vram_planner.o"
sim="obj/hsaco_gate.o obj/grid_planner.o /srv/dev-bulk/builds/hy41/prefill/lists/after/gguf.o /srv/dev-bulk/builds/hy41/prefill/order/kfd.o"
g++ -o hy41_np obj/noprompt.o $core -lpthread -ldl & g++ -o hy41_all obj/engine.o obj/prompt.o $core -lpthread -ldl & g++ -o replay_np obj/noprompt.o $sim -lpthread -ldl & g++ -o replay_all obj/engine.o obj/prompt.o $sim -lpthread -ldl & wait
