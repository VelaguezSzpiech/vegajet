cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O
bash ../../light.sh g++ -std=c++20 -O2 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists && bash ../../heavy.sh timeout 590 bash ../work/arms9.sh weights
