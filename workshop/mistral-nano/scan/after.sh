#!/bin/sh
# Wait for verified download, scan for zeroed weights, install on the INTENSO NVMe.
set -e
S=/srv/ai/work/mistral5-nano-gguf; F=NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4-MTP.gguf
until [ -s $S/verify.log ]; do sleep 60; done
grep -q ': OK' $S/verify.log || { echo VERIFY FAILED; cat $S/verify.log; exit 1; }
echo verified; cd /srv/dev-bulk/builds/m5n/scan; python3 zscan.py $S/$F
free=$(df -B1G --output=avail $MNT/ai-active | tail -1)
[ $free -ge 77 ] || { echo "not moved: only ${free} GiB free on INTENSO"; exit 0; }
D=$MNT/ai-active/models/mistral/nemochonk-nano-95b-q8-mxfp4; mkdir -p $D /srv/ai/models/mistral
cp $S/$F $S/SHA256SUMS $D/ && (cd $D && sha256sum -c SHA256SUMS) && rm $S/$F
ln -sfn $D /srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4; echo installed $D; df -h $MNT/ai-active | tail -1
