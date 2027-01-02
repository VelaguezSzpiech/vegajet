#!/bin/bash
# The probe itself on the simulated card: same program and files as gap.sh, without the command programs (the simulator has no command processor).
O=/srv/dev-bulk/builds/hy41/plain2; Q=/srv/dev-bulk/builds/hy41/q8/hs; export VJ_ALLOW_GPU=1 VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4 GAP_NO_CLOCKS=1
timeout 2400 /srv/dev/projects/irongate/sim/forecast $O/hy41_gap --gpu QW $O/mod/vj_kfd_base.hsaco $O/mod/vj_hy41_gap.hsaco $Q/q8s_attn/q8s_attn.hsaco $Q/sub/vj_hy41_q8s_sub.hsaco; echo "rc=$?"
