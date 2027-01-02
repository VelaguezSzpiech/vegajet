set -eu
gpuq verify
set -- group*.bin
test "$#" = 10
exec ./bench "$@"
