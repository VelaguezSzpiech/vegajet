cd /srv/dev/projects/hy41-flash/ffn/raw; O=/srv/dev-bulk/builds/hy41/ffn/raw; W=x
B=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+lin+split_r2
g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/waits || exit 1
g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_launch_cache.cpp core/gguf_reader.cpp -o $O/cache || echo "cache test not built"
python3 -B tools/hy41_wait_resources.py $O/run/mod > $O/limits; grep "site_in4\|duo" $O/limits
for f in @card@lines@ahead @card@lines@ahead@mix @card@lines@ahead@next; do echo "== $f"; timeout 280 $O/waits $B$f < $O/limits; echo "rc=$?"; done
