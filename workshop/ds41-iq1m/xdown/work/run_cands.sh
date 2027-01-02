#!/bin/bash
X=/srv/dev/projects/ds41-iq1m/xdown/work; M=/srv/dev/projects/ds41-iq1m/main/work/hs50
for v in "$@"; do
  echo "===== CANDIDATE $v ====="
  VJ_GPU_DEVICES=0 $X/build/q8_dot4_probe $M $X/cand/$v \
    $X/cand/$v/vj_ds41_iq1m_gu_row1_m6_f32_iq1s.hsaco \
    $X/cand/$v/vj_ds41_iq1m_gu_m6_f32_iq1s.hsaco \
    $X/cand/$v/vj_ds41_iq1m_gu_m6s1_f32_iq1s.hsaco \
    $X/cand/$v/vj_ds41_iq1m_down_m6_f32_iq1s.hsaco | grep -E '^VERIFY|^m=|22x36|OVERALL|M1 '
done
