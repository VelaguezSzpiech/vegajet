# t.sh SRC [TOOLCHAIN]   one compile, registers, where scratch is touched
cd /srv/dev-bulk/builds/hy41/draft2/w4; R=${2:-/opt/rocm-6.4.1}; O=/srv/dev-bulk/builds/hy41/draft2/rd/t; n=$(basename $1 .hip)
ROCM_PATH=$R timeout 100 $R/bin/hipcc --genco --no-gpu-bundle-output --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -x hip $1 -o $O/$n.hsaco 2>&1 | grep error
/opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/$n.hsaco | grep -E 'vgpr_count|vgpr_spill|private_segment_fixed' | tr -s ' ' | tr '\n' ' '
/opt/rocm-6.4.1/llvm/bin/llvm-objdump -d $O/$n.hsaco > $O/$n.isa; echo; grep -n "scratch\|buffer_store_dword.*s\[0:3\]\|buffer_load_dword.*s\[0:3\]" $O/$n.isa | cut -c1-70 | awk -F: '{print int($1/50)*50}' | uniq -c | head -20
