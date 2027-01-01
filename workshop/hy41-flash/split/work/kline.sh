set -e; O=/srv/dev-bulk/builds/hy41/line; export TMPDIR=$O R=/opt/rocm-6.4.1; cd /srv/dev/projects/hy41-flash/split/src
one() { n=$1; shift; ROCM_PATH=$R $R/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "$@" -o $O/$n.bundle
 $R/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/mod/$n.hsaco; rm $O/$n.bundle; $R/llvm/bin/llvm-objdump -d $O/mod/$n.hsaco > $O/isa/$n.isa
 echo "$n $(stat -c%s $O/mod/$n.hsaco): $($R/llvm/bin/llvm-readelf --notes $O/mod/$n.hsaco | grep -E 'vgpr_count|vgpr_spill|sgpr_spill|group_segment_fixed|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"; }
S="-x hip ops/kernels/vj_hy41_site.hip"; F="-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND"
one site4_send $F $S; one site4_line $F -DVJ_HY_SITE_LINE $S; one site4_line_log $F -DVJ_HY_SITE_LINE -DVJ_HY_SITE_LOG $S
cmp $O/mod/site4_send.hsaco $(ls /srv/dev-bulk/builds/hy41/split6/mod/site4_send.hsaco) && echo "site4_send unchanged"
python3 -B tools/hy41_barrier_check.py $O/mod/site4_send.hsaco $O/mod/site4_line.hsaco $O/mod/site4_line_log.hsaco
