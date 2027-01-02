#!/bin/sh
# Run once verify.log says OK: bit-exact check of every rank piece, then one rank's upload on card 1.
F=${1:-/srv/ai/work/mistral5-nano-gguf/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf}
[ -e "$F" ] || F=/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf
B=/srv/dev-bulk/builds/m5n/packer/work
nice $B/build/vj_m5n_gguf "$F" check --threads 8 > $B/real_check.log 2>&1
echo "check rc=$?" >> $B/real_check.log
/usr/local/bin/gpuq run --cards 1 --wait 900 --max-sec 120 --purpose m5n-packer-load -- $B/vj_m5n_hipload "$F" 1 --threads 8 > $B/real_load.log 2>&1
echo "load rc=$?" >> $B/real_load.log
