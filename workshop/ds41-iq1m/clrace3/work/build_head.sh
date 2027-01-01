set -e
P=/srv/dev/projects/ds41-iq1m; S=$P/clrace3/src; O=${1:-$P/clrace3/work/mods/head_v11}; TC=/opt/rocm-6.4.1; n=vj_ds41_dspark_head # 6.4.1 built the module in use: the old kernels stay the same code
export TMPDIR=$P/clrace3/work/tmp; mkdir -p $TMPDIR $O; cp $P/dspark/work/mods/head_accept/vj_kfd_base.hsaco $O/
nice -n19 $TC/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include $EXTRA -o $O/$n.bundle $S/ops/kernels/$n.hip
$TC/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco --unbundle
rm $O/$n.bundle
python3 -B $S/tools/vj_strict_gate.py --max-vgpr 72 --max-lds 32768 --gate-bin-dir $P/dspark/work/gatebin --skip-manifest --src $S/ops/kernels/$n.hip --kernarg-map $S/ops/kernels/$n.kernargs $O/$n.hsaco | grep -E "chain_iv|FAIL|OK|RESULT"
(cd $O; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
