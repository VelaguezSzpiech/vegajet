cd /srv/dev/projects/hy41-flash/ffn/trips; O=/srv/dev-bulk/builds/hy41/ffn/trips2/cpu; mkdir -p $O/all; G=/srv/dev-bulk/builds/hy41/draft2/eng15/mod; N=/srv/dev-bulk/builds/hy41/ffn/trips2/hand/mod; export TMPDIR=$O
B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64+downsl@card@lines@mix@ahead@query@last@trips@gate1@core2
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
C="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I."
$C tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/real_arms -lpthread; echo "arms rc=$?"
$C -DHY41_EMU tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/waits; echo "waits rc=$?"
ln -sf $G/*.hsaco $O/all/; ln -sf $N/vj_hy41_{trips2,out_t,split_last_t}.hsaco $O/all/
(cd $O/all && for f in *.hsaco; do echo "$(sha256sum < $f | cut -d' ' -f1) $(stat -Lc %s $f) $f"; done > SHA256SUMS); python3 -B tools/hy41_wait_resources.py $O/all > $O/limits; /usr/bin/grep "_t \|split_last" $O/limits
echo "== lists"; timeout 900 $O/real_arms $W $B,$B@trips2 --direct --upto 1300; echo "rc=$?"
