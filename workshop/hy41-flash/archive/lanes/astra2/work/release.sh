#!/bin/bash
set -eu
B=/srv/dev-bulk/builds/hy41/astra2; E=$B/../draft2/eng18; O=$B/first; R=/opt/rocm-6.4.1
v=qkfirstseq; extra=
if [ "${1:-}" = rev ]; then v=$v-rev; extra=-DVJ_HY41_REVERSE_PRODUCTS; O=$B/rev; fi
mkdir -p $O/mod
cp -a "$E/mod/." "$O/mod/"
cp "$E/nx-attn.txt" "$O/"
export ROCM_PATH=$R TMPDIR=$O
n=vj_hy41_trips2.hsaco; f=$O/mod/$n; k=vj_hy41_lin_qk_t
cd ../src
$R/bin/hipcc --genco --no-gpu-bundle-output --offload-arch=gfx906 -O3 -DVJ_HY41_ROTARY_FIRST $extra -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -x hip ops/kernels/vj_hy41_trips2.hip -o "$f"
$E/hsaco_gate "$f"
python3 -B tools/hy41_hazard_check.py "$f"
python3 -B tools/hy41_barrier_check.py "$f"
python3 -B tools/hy41_fp_check.py "$f:$k" "$E/mod/$n:$k"
cmp "$f" "$B/$v/$n"
cd "$O/mod"
for m in *.hsaco; do echo "$(sha256sum "$m" | cut -d' ' -f1) $(stat -c%s "$m") $m"; done >SHA256SUMS
awk '{print $1"  "$3}' SHA256SUMS | sha256sum --quiet -c -
wc -l SHA256SUMS
