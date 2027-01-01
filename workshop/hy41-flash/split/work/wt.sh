cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O
bash ../../light.sh g++ -std=c++20 -O1 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits && bash ../../light.sh bash ../work/arms9.sh waits
