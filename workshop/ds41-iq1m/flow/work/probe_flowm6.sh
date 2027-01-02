#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1
# Assemble clean overlay hsflowm6 (ONLY the 10 new 6-row Flow objects) and joined_flowm6
mkdir -p hsflowm6 joined_flowm6
rm -f hsflowm6/*.hsaco hsflowm6/SHA256SUMS joined_flowm6/*.hsaco joined_flowm6/SHA256SUMS
cp hsbf16m6/vj_ds41_iq1m_bf16_m6.hsaco hsflowm6/
cp hspostprep6/vj_ds41_iq1m_post_m6.hsaco hsflowm6/
cp hspostprep6/vj_ds41_iq1m_prepare_m6.hsaco hsflowm6/
cp hshcm6/vj_ds41_iq1m_hc_m6.hsaco hsflowm6/
cp hsposthcm6/vj_ds41_iq1m_post_hc_m6.hsaco hsflowm6/
cp hsidxqprep6/vj_ds41_iq1m_idx_q_prep_m6.hsaco hsflowm6/
cp hsargmax6/vj_ds41_iq1m_argmax_m6.hsaco hsflowm6/
cp hsengram6/vj_ds41_iq1m_engram_m6.hsaco hsflowm6/
cp hscompress6/vj_ds41_iq1m_compress_m6.hsaco hsflowm6/
cp hsp2psync6/vj_ds41_iq1m_p2p_sync_m6.hsaco hsflowm6/
(cd hsflowm6; for x in *.hsaco; do echo "$(sha256sum "$x"|cut -d' ' -f1) $(stat -c%s "$x") $x"; done >SHA256SUMS)
cp ../../main/work/hs50/*.hsaco joined_flowm6/
cp hsflowm6/*.hsaco joined_flowm6/
(cd joined_flowm6; for x in *.hsaco; do echo "$(sha256sum "$x"|cut -d' ' -f1) $(stat -c%s "$x") $x"; done >SHA256SUMS)
nice -n19 python3 -B ../src/tools/ram_t1_preflight.py joined_flowm6
# Rebuild updated kfd_backend.cpp + iq_flow_m6_probe
C="-O2 -march=znver1 -Wall -Wextra -Wno-unknown-pragmas -std=c++17 -pthread -ffunction-sections -fdata-sections -I../src -I../src/include -I/usr/include/libdrm -Ibuild/generated"
nice -n19 g++ $C -c ../src/core/ds41_iq1m_kfd_backend.cpp -o link14/ds41_iq1m_kfd_backend.cpp.o
nice -n19 g++ $C ../src/tools/iq_flow_m6_probe.cpp $(find link14 -name '*.o' ! -name 'ram_t1_decode.cpp.o') -Wl,--gc-sections -o iq_flow_m6_probe
nice -n19 timeout 40 ./iq_flow_m6_probe --cpu
