set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split6 L=/srv/dev-bulk/builds/hy41/line; export TMPDIR=$L
g++ -std=c++20 -O1 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm tools/hy41_split_probe.cpp $(ls $O/obj/*.o | grep -v hy41_engine) -o $L/split_probe -lpthread -ldl
for m in vj_kfd_base vj_hy41_q8s_attn; do cp $O/mod/$m.hsaco $L/mod/; done; cp $O/mod/vj_hy41_step.hsaco $L/mod/
(cd $L/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
