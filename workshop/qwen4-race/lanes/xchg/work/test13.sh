#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 SIM_WORKERS=3
nice -n 19 python3 -B - "$O" <<'PY'
import sys,pathlib
O=pathlib.Path(sys.argv[1]);s=pathlib.Path('work/ready.cpp').read_text()
s=s[:s.index(' for(size_t row=0;row<bufs.size()',s.index('vj_q4_ar_stripe<<<'))]+'''
 for(size_t row=0;row<bufs.size();row+=1024)for(int w=0;w<4;w++){
   bufs[row+768+w]=0;bufs[row+512+144+w]=uint64_t(~salt)<<32|~salt;
   if(row/stride==1){bufs[row+256+w]=0;bufs[row+144+w]=uint64_t(salt)<<32|salt;}
 }
 rx=(uint64_t*)up(bufs);for(int r=0;r<3;r++) a.ar.rx[r]=rx+r*stride;
 for(unsigned me:{1u,0u}) {
  a.ar.me=me; vj_q4_ar_split8<<<dim3(4,m),256>>>(a); if(hipDeviceSynchronize())return 5;
 }
 unsigned st=0;if(hipMemcpy(&st,a.ar.status,4,hipMemcpyDeviceToHost))return 6;
 return st?7:0;
}
'''
(O/'test13.cpp').write_text(s)
PY
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -std=c++20 $O/test13.cpp -o $O/test13 -Wl,-rpath,$R/lib
for m in 30 16; do
 tail -1 /srv/dev/projects/irongate/sim/VERSIONS
 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/test13 $m
done
