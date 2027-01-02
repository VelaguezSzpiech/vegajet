cd /srv/dev/projects/hy41-flash/ffn/trips; O=/srv/dev-bulk/builds/hy41/ffn/trips; G=/srv/dev-bulk/builds/hy41/draft2/eng12/mod
B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2+gu64@card@lines@ahead
VG=114 SG=84 LD=22308
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
C="g++ -std=c++20 -O2 -w -I."
$C -DHY41_EMU tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/real_arms; echo "arms rc=$?"
$C tools/hy41_arm_list.cpp -o $O/arm_list; echo "list rc=$?"
$C -DHY41_EMU tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/waits; echo "waits rc=$?"
$C -DHY41_EMU tests/test_hy41_relay_wait.cpp -o $O/relay_wait 2>/dev/null || $C -DHY41_EMU tests/test_hy41_relay_wait.cpp core/gguf_reader.cpp -o $O/relay_wait; echo "relay rc=$?"
mkdir -p $O/all; ln -sf $G/*.hsaco $O/all/; ln -sf $O/mod/site4_send64_mix_poll1.hsaco $O/all/
(cd $O/all && for f in *.hsaco; do echo "$(sha256sum < $f | cut -d' ' -f1) $(stat -Lc %s $f) $f"; done > SHA256SUMS); python3 -B tools/hy41_wait_resources.py $O/all > $O/limits; grep mix $O/limits
echo "== lists"; timeout 500 $O/real_arms $W $B@mix,$B@poll1 --direct --upto 1300; echo "rc=$?"
echo "== waits"; for f in @mix @poll1; do timeout 280 $O/waits $B$f < $O/limits; echo "$f rc=$?"; done
echo "== relay"; timeout 280 $O/relay_wait $VG $SG $LD; echo "rc=$?"
