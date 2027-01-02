#!/bin/bash
# publish.sh "NOTE for VERSIONS": simdev becomes sim in one step (exchange of two folders), the old one stays as sim.bak-TIME
set -e; cd /srv/dev/projects/irongate; T=$(date +%m%d-%H%M); N=sim.new-$$; mkdir $N
cp -a sim/{VERSIONS,forecast,zero} $N/; cp -a sim/bench $N/; cp -a simdev/{README.md,calib.py,card.py,cases.py,emu.cpp,emu.so,engine.py,fakehip.inc,fakekfd.cpp,fakekfd.so,hist.py,isa.py,judge_model.py,record.py,scan.py,timing.py,tests} $N/; rm -rf $N/tests/__pycache__
V=$(cd $N && python3 -B -c "import card; print(card.version())"); ls -la --time-style=+%H:%M $N/emu.so | awk '{print $6}'
echo "$V  published $(date '+%Y-%m-%d %H:%M'), $1" >> $N/VERSIONS
python3 - $N <<'P'
import ctypes,sys
r=ctypes.CDLL(None,use_errno=True).renameat2(-100,sys.argv[1].encode(),-100,b'sim',2)
sys.exit(r and ctypes.get_errno())
P
echo "runs started with the OLD version and still alive (their summary may carry the new name):"
for p in $(pgrep -f 'irongate/sim/record.py'); do [ "$(ps -o comm= -p $p)" = python3 ] && tr '\0' ' ' < /proc/$p/cmdline | cut -c1-260 && echo; done | tee /srv/dev-bulk/irongate/scripts/old-runs-$T.txt
mv $N sim.bak-$T; echo "published $V, old version in sim.bak-$T"; cat sim/VERSIONS
