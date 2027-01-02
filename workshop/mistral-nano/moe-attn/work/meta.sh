#!/bin/sh
R=/srv/dev/opt/therock-7.12/llvm/bin; [ -x $R/llvm-readelf ] || R=/srv/dev/opt/therock-7.12/lib/llvm/bin
$R/llvm-readelf --notes "$1" | awk '/ \.group_segment_fixed_size|\.name:|\.private_segment_fixed_size|\.sgpr_count|\.vgpr_count|\.vgpr_spill_count|\.sgpr_spill_count/' | grep -v '\.offset\|\.size'
$R/llvm-objdump -t "$1" | awk '$0 ~ / F .text/ {print "bytes", $(NF-2)==".protected"?$(NF-1):$(NF-1), $NF}'
