cd /srv/dev/projects/ds41-iq1m/clrace8/work/tab; rm -f tl.txt.*
SIM_TL=$PWD/tl.txt ./s.sh ./o/tab $1 | cut -c1-140; /opt/rocm-6.4.1/lib/llvm/bin/llvm-objdump -d o/tab-hip-amdgcn-amd-amdhsa-gfx906.out > o/tab.dis; for f in tl.txt.*; do case $f in *.${G:-60}) python3 an.py $f o/tab.dis tab_gu_iq1s_k16|head -${2:-25};; esac; done
