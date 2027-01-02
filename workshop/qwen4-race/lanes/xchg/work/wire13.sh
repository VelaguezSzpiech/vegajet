#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 SIM_WORKERS=3
nice -n 19 python3 -B - "$O" <<'PY'
import sys,pathlib
O=pathlib.Path(sys.argv[1]);s=pathlib.Path('src/swarm-probe/xchg.cpp').read_text();target='        auto args=[&](Result& z,F& v)'
a=s.index(target);b=s.index('    puts("PASS split: 3 ranks',a)
s=s[:a]+'''        if (M==16 || M==30) {
            FILE* file=fopen((std::string(getenv("TMPDIR"))+"/wire"+std::to_string(M)).c_str(),"wb");assert(file);
            for(int r=0;r<3;r++) fwrite(x[r].data(),4,M*kD,file);
            auto save=[&](auto& v){fwrite(v.data(),sizeof(v[0]),v.size(),file);};
            save(res);save(gamma);save(inj);
            for(auto& peer:wire)for(auto& v:peer)save(v);fclose(file);
        }
    }
    return 0;
''' +s[s.index('\n}',b):]
(O/'dump13.cpp').write_text('#include <string>\n'+s)
PY
nice -n 19 g++ -ffp-contract=off -std=c++20 -O2 -Isrc $O/dump13.cpp -o $O/dump13
nice -n 19 $O/dump13 $O/row.bin split8
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -std=c++20 work/wire13.cpp -o $O/wire13 -Wl,-rpath,$R/lib
for m in 30 16; do
 tail -1 /srv/dev/projects/irongate/sim/VERSIONS
 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/wire13 $m $O/wire$m
done
