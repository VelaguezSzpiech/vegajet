cd /srv/dev/projects/ds41-iq1m/clkern/work
./run.sh k2 ab3-k2-p16 16 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=41 VJ_IQ_EXACT=1 &
sleep 3; ./run.sh k2 ab3-k2-p1200 1200 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=41 &
wait
