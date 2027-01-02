cd /srv/dev/projects/ds41-iq1m/noram/work
while pgrep -f 'noram/work/lossy_all.sh|^bash lossy_all.sh' > /dev/null; do sleep 5; done
bash lossy.sh N5 ref-code,ref-multi_turn_chat,ref-technical,ref-prose q8,k83q8 95
