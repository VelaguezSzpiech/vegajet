cd /srv/dev/projects/ds41-iq1m/clkern/work
./run.sh k1 ab2-k1-p16 16 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=41 &
sleep 3; ./run.sh /srv/dev/projects/ds41-iq1m/main/work/step/ov_26c75802 ab2-base6-p16 16 VJ_IQ_SWEEP_M=6 VJ_IQ_SWEEP_REPS=41 &
sleep 3; ./run.sh k1 ab2-k1-p1200 1200 VJ_IQ_SWEEP_M=1,6 VJ_IQ_SWEEP_REPS=41 &
wait
