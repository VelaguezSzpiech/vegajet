cd /srv/dev/projects/hy41-flash/split/src; export OUT=/srv/dev-bulk/builds/hy41/line; bash tools/hy41_split_build.sh kernels-a && python3 -B tools/hy41_barrier_check.py $OUT/mod/vj_hy41_split_{in2,norm2}{,_log}.hsaco; bash tools/hy41_split_build.sh fp
(cd $OUT/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
