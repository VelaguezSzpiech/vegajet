set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/line; export TMPDIR=$O
g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists
g++ -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp -o $O/arm_list
g++ -std=c++20 -O2 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits
W=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf; U=ffn+dense+slice+site4+early+screen+q8attn+engram+grids+q8s+units+iq2+beside+split_r2
timeout 600 $O/test_lists $W $U@card@send@ahead,$U@card@line@ahead,$U@card@line --direct
$O/arm_list $U@card@line 100 | grep -c site4_line
