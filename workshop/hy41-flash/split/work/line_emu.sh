set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/line; export TMPDIR=$O
F="-DVJ_HY_SITE4 -DVJ_HY_SITE_SEND"; E="g++ -std=c++20 -O2 -w -DHY41_EMU -I. -x c++ -c ops/kernels/vj_hy41_site.hip"
$E $F -o $O/emu/send.o; $E $F -DVJ_HY_SITE_LINE -o $O/emu/line.o; $E $F -DVJ_HY_SITE_LINE -DVJ_HY_SITE_LOG -o $O/emu/line_log.o
g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_site_line.cpp $O/emu/send.o $O/emu/line.o -o $O/test_line
g++ -std=c++20 -O2 -w -DHY41_EMU -DHY41_TEST_LOG -I. tests/test_hy41_site_line.cpp $O/emu/send.o $O/emu/line_log.o -o $O/test_line_log
timeout 400 $O/test_line; timeout 400 $O/test_line_log
