#!/bin/bash
# sim_repack.sh   the real kernels and the unchanged probe on the simulated card, all parts of parts76.bin in groups of layers (one process for all of them needs more than the 700 MiB of sim.sh), then one spoiled byte in the
# decode order of the data file: must FAIL at that part only. No card. Deletes nothing.
cd "$(dirname "$0")"; O=/srv/dev-bulk/builds/hy41/prefill/repack; F=/srv/dev/projects/irongate/sim; L=$O/sim-parts.log; ok=1; t=$(mktemp -d "${TMPDIR:-/tmp}/repack.XXXXXX")
{ date; tail -1 $F/VERSIONS; sha256sum $O/repack_probe $O/mod/*.hsaco; } > $L
one() { SUMMARY=$O/sim-parts-$1.json ../../sim.sh timeout 1500 $F/forecast $O/repack_probe $O/mod --data $O/parts76.bin --layers $2 --rounds 1 > $t/$1 2>&1; echo "rc=$?" >> $t/$1; }
one a 0 & one b 1 & one c 6 & wait; one d 15 & one e 16 & one f 19 & wait; one g 30
for g in a b c d e f g; do echo "== $g" >> $L; cat $t/$g >> $L; grep -q '^rc=0$' $t/$g && grep -q '^REPACK PASS' $t/$g || { ok=0; echo "group $g not passed"; }; done
p=$(grep -c '^CHECK.*: PASS' $L); [ $p = 85 ] || { ok=0; echo "$p of 85 parts"; }; ! grep -q '^CHECK.*: FAIL' $L || ok=0
../../heavy.sh python3 -I - $O <<'P'
import struct,sys
O=sys.argv[1]; b=open(O+'/parts76.bin','rb'); H=struct.Struct('<IIIxxxxQ'); h=H.unpack(b.read(H.size)); E=struct.Struct('<16sIIIIIIQQ'); o=open(O+'/spoiled.bin','wb'); o.write(H.pack(*h)); n=0
for k in range(h[1]):
    e=b.read(E.size); f=E.unpack(e)
    if f[1]!=6: b.seek(f[7]+f[8],1); continue
    body=bytearray(b.read(f[7]+f[8]))
    if f[0].startswith(b'up_down'): body[f[7]+1234567]^=1
    o.write(e); o.write(body); n+=1
o.seek(0); o.write(H.pack(h[0],n,h[2],h[3]))
P
../../sim.sh timeout 1500 $F/forecast $O/repack_probe $O/mod --data $O/spoiled.bin --rounds 1 > $O/sim-spoiled.log 2>&1; r=$?; k=$(grep -c '^CHECK.*: FAIL' $O/sim-spoiled.log)
[ $r = 5 ] && [ $k = 1 ] && grep -q '^CHECK layer 6 up_down.*: FAIL' $O/sim-spoiled.log && echo "PLANT one spoiled byte found, at its part only" >> $L || { ok=0; echo "spoiled byte: rc $r, $k parts"; }
[ $ok = 1 ] && echo "SIM PASS 85 parts" | tee -a $L || { echo "SIM INCOMPLETE" | tee -a $L; exit 1; }
