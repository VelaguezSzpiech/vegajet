set -e
P=/srv/dev/projects/ds41-iq1m; S=$P/clrace3/src; O=$P/clrace3/work/mods/body_v10; TC=/srv/dev/opt/therock-7.12; n=vj_dspark_tp3_ar_post
export TMPDIR=$P/clrace3/work/tmp; mkdir -p $TMPDIR
nice -n19 $TC/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include -ffp-contract=off -mllvm -disable-machine-licm -o $O/$n.bundle $S/ops/kernels/$n.hip
$TC/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco --unbundle
python3 -B $S/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 512 --gate-bin-dir $P/dspark/work/gatebin --skip-manifest --src $S/ops/kernels/$n.hip --kernarg-map $S/ops/kernels/$n.kernargs $O/$n.hsaco | tail -8
