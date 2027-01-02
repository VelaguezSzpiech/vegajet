set -e
S=/srv/dev/projects/ds41-iq1m/clrace3/src; O=/srv/dev/projects/ds41-iq1m/clrace3/work/mods/body_v9; TC=/srv/dev/opt/therock-7.12; n=vj_dspark_attn_rp
export TMPDIR=/srv/dev/projects/ds41-iq1m/clrace3/work/tmp; mkdir -p $TMPDIR
F=$(python3 - <<'P'
import re
m=open('/srv/dev/projects/ds41-iq1m/clrace3/src/cmake/hsaco_manifest.cmake').read()
r=re.search(r'vj_hsaco_register\(NAME vj_dspark_attn_rp\s+SRC (\S+)([^)]*)\)',m).group(2)
f=re.search(r'FLAGS(.*?)(?:WHEN_EXISTS|LANE|$)',r,re.S); print(' '.join(f.group(1).split()) if f else '')
P
)
echo "flags $F"
nice -n19 $TC/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I$S -I$S/include $F -o $O/$n.bundle $S/ops/kernels/$n.hip
$TC/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco --unbundle
python3 -B $S/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 1024 --gate-bin-dir /srv/dev/projects/ds41-iq1m/dspark/work/gatebin --skip-manifest --src $S/ops/kernels/$n.hip --kernarg-map $S/ops/kernels/$n.kernargs $O/$n.hsaco | tail -3
