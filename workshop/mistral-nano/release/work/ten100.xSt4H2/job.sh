set -eu
gpuq verify
export QUICK=1
exec ./shipbench ../wavesplit/group_1024*bin ../wavesplit/group_1536*bin ../wavesplit/group_3072x1*bin ../wavesplit/group_3072x4*bin ../wavesplit/group_87392*bin
