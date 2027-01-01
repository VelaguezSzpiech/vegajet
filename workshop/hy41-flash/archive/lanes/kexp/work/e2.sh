set -e
S=vj_hy41_q8_row1.hip
python3 gates.py; touch ../src/core/hsaco_gate.cpp
./probe.sh hy41_row1_probe hy41_row1_probe2
./probe.sh hy41_exp_probe hy41_exp_probe2
