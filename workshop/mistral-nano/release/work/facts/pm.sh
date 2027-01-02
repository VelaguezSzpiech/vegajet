set -eu
gpuq verify
exec /srv/dev/opt/therock-7.12/bin/rocprofv3 --kernel-trace --pmc SQ_WAVES SQ_LDS_BANK_CONFLICT TCC_HIT TCC_MISS SQ_INSTS_VALU --output-format csv -d "$PWD/pmc" -- ./pm ../wavesplit/group_1024*768x3072.bin ../wavesplit/group_1376x3072.bin ../wavesplit/group_87392x3072.bin
