RE=/opt/rocm/llvm/bin/llvm-readelf
for f in "$@"; do echo == $f; $RE --notes $f | grep -E "^\s+\.name:|group_segment_fixed|\.vgpr_count|\.sgpr_count|spill_count|private_segment_fixed|max_flat" | grep -v "name: *_ZN\|name: *__hip" | paste -sd' ' | sed 's/\.name:/\n.name:/g'; done
