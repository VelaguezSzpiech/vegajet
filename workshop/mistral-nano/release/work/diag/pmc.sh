set -eu
gpuq verify
exec /srv/dev/opt/therock-7.12/bin/rocprofv3 --kernel-trace --pmc SQ_WAVES SQ_LDS_BANK_CONFLICT TCC_HIT TCC_MISS --output-format csv -d "$PWD/pmc" -- "$@"
