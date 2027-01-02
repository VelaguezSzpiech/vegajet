set -e; cd /srv/dev/projects/hy41-flash/split/src; export OUT=/srv/dev-bulk/builds/hy41/line; W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
mkdir -p $OUT/keep; mv $OUT/emu/*.o $OUT/keep/ 2>/dev/null || true
bash tools/hy41_split_build.sh emu; timeout 300 $OUT/test_split $W 1,2; timeout 300 $OUT/test_split $W 1,2 1027 log
bash tools/hy41_split_build.sh kernels-a
python3 -B tools/hy41_barrier_check.py $OUT/mod/vj_hy41_split_{in2,norm2}{,_log}.hsaco
