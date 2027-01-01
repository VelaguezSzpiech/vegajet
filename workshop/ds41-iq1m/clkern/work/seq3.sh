cd /srv/dev/projects/ds41-iq1m/clkern/work
./run.sh k3 ab4-k3-bal1 16 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=41 VJ_IQ_EXACT=1 &
sleep 2; ./run.sh k3 ab4-k3-bal0 16 VJ_IQ_SWEEP_M=6 VJ_IQ_SWEEP_REPS=41 VJ_FLOW_DENSE_BALANCE=0 &
sleep 2; ./run.sh k3 ab4-k3-p1200 1200 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=41 &
wait
