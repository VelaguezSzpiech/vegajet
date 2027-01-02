set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=$MNT/coding/opt/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco hs21c/vj_ds41_iq1m_index.hsaco --proposal ../src/proofs/iq-attn-chain/rope.json --actual-block 256 >rope.compiler
nice -n19 g++ -std=c++17 -O1 -no-pie -fsanitize=address,undefined -I../src -I../src/include ../src/tests/test_iq_chain.cpp -o chainabi
nice -n19 timeout 20 ./chainabi
bash link14.sh chain21
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py hs21c
nice -n19 ./t1-chain21 --dry /srv/ai/work/*iq1m/*00001-of*.gguf h275.place hs21c survey-in newdir survey chain-paired
bash prefix21.sh
