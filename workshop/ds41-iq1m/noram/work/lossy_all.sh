cd /srv/dev/projects/ds41-iq1m/noram/work; A=full,fullb,k83,q8,k83q8; P=ref-code,ref-multi_turn_chat; Q=ref-technical,ref-prose
bash lossy.sh N1 $P $A 95
grep -q 'lossy PASS' cards/N1.log || { echo "N1 failed, stopping"; tail -3 cards/N1.log; exit 1; }
bash lossy.sh N2 $Q $A 95
bash lossy.sh N3 $P,$Q full,k83q8 95 attn
bash lossy.sh N4 $P,$Q k83q8 60 all
