#!/bin/bash
# grey.sh FILE BATCH          rows of a card run between limit and cap: compute them on the CPU (real weights)
# grey.sh test                small model: a file made here must pass with the same and with half the batch, a changed card value must fail
W=$(cd "$(dirname "$0")" && pwd); O=/srv/dev-bulk/builds/hy41/prefill/local; R=/srv/dev/projects/hy41-flash
if [ "$1" != test ]; then MODEL=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf GREY=$1 exec $R/heavy.sh timeout 7000 $O/flow3 42 $2 1 0 42 $O/bulk 0 $2; fi
run() { $R/heavy.sh timeout 2000 $O/flow3 3 $1 1 0 3 $O/bulk 0 $1 | grep -E '^(GREY|FAIL|note)'; }
for l in 0 1 2; do for row in 3 37; do rm -f $O/grey-t.bin; echo "== layer $l row $row"; PICK=$l MAKE_GREY=$O/grey-t.bin ROW=$row OUT=flow3 $W/local.sh 64 40 3 | grep -E '^(LOCAL|FAIL)'
  GREY=$O/grey-t.bin run 64; GREY=$O/grey-t.bin run 32
  python3 - $O/grey-t.bin <<'P'
import sys,struct,array
b=bytearray(open(sys.argv[1],'rb').read()); i=0; blocks=[]
while i<len(b): z=struct.unpack_from('<Q',b,i)[0]; blocks.append((i+8,z)); i+=8+z
o,z=blocks[-2]                                            # own values of card 1
a=array.array('f'); a.frombytes(bytes(b[o:o+z])); a=array.array('f',[x*1.00002 for x in a]); b[o:o+z]=a.tobytes(); open(sys.argv[1],'wb').write(b)
P
  echo "-- card 1 changed by 2e-5, must fail"; GREY=$O/grey-t.bin run 64 | tail -2; done; done; rm -f $O/grey-t.bin; echo DONE
