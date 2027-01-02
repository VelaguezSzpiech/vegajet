#!/bin/sh
export LD_LIBRARY_PATH=/srv/dev/opt/therock-7.12/lib
exec ./gemv_bench "$@"
