#!/bin/bash
# tbuild.sh site|addr|real|sim   tests of the draft step from w-early, into dsite/
set -e; cd /srv/dev-bulk/builds/hy41/decode3/w-early; B=/srv/dev-bulk/builds/hy41/decode3/dsite; b=/srv/dev-bulk/builds/hy41/draft/tp; I="-I. -I$b/cmake/generated -Iinclude -I/usr/include/libdrm"; export TMPDIR=$B/tmp
for x in "$@"; do case $x in
site) g++ -std=c++20 -O2 -march=native -ffp-contract=off -w -DHY41_EMU $I tests/test_hy41_draft_site.cpp tests/hy41_draft_site_emu.cpp -o $B/test_site;;
duo) g++ -std=c++20 -O2 -march=native -ffp-contract=off -w -DHY41_EMU $I tests/test_hy41_draft_duo.cpp tests/hy41_draft_q8_emu.cpp tests/hy41_draft_{site,skip}_emu.cpp -o $B/test_duo;;
addr) g++ -std=c++20 -O1 -w $I tests/test_hy41_draft_addr.cpp -o $B/test_addr;;
real) g++ -std=c++20 -O2 -march=native -ffp-contract=off -w -DHY41_EMU $I tests/test_hy41_draft_realstep.cpp tests/hy41_draft_q8_emu.cpp tests/hy41_draft_{site,skip}_emu.cpp $b/obj/gguf_reader.o -o $B/realstep;;
sim) g++ -std=c++20 -O1 -w $I tools/hy41_draft_simstep.cpp /srv/dev-bulk/builds/hy41/decode3/dmri/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $B/simstep;;
esac; echo "built $x"; done
