#!/bin/bash
export HY41_BASE=/srv/dev-bulk/builds/hy41/dsexp/pack1/base/vj_kfd_base.hsaco VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 SIM_WORKERS=4 ITERS=1 SIM_TRACES=/srv/dev-bulk/builds/hy41/attn/down/tr/gu
exec /srv/dev/projects/irongate/sim/forecast /srv/dev-bulk/builds/hy41/dsexp/pack1/bin/hy41_exp_probe --gpu "$1"
