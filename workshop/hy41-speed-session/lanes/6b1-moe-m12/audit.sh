#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export TMPDIR="$PWD/build"
dir=$(mktemp -d build/planner.XXXXXX)
python3 -B /srv/dev/projects/vj-hy41-cert-1229/tools/hy41/slots/cpu_bounded.py source "$dir"
g++ -std=c++20 -O2 -Isource -Isource/include -I../../build/generated -I/usr/include/libdrm \
    -DHY41_WITH_PROMPT -DVJ_CPU_STANDIN -ffunction-sections -fdata-sections \
    audit.cpp "$dir/cpu_prompt.cpp" -Wl,--gc-sections -o build/audit
build/audit < /srv/dev-bulk/builds/hy41/phase1-1229/v3/passive/build/engines/hy41/arm.txt | tee build/audit.txt
python3 -B - <<'PY'
import csv,re
baseline={}
for line in open('build/audit.txt'):
    if 'mode=0' in line:
        c,draft,_,ctx,free,nxt,*_=map(int,re.findall(r'=(\d+)',line))
        baseline[c,line[:2].lower(),draft]=(ctx,free,nxt)
checks=0
for row in csv.DictReader(open('../0b-admission/admission.csv')):
    if row['case'] in ('max','next'):
        ctx,free,nxt=baseline[int(row['width']),row['cache'],int(row['draft'])]
        expected=(ctx,free) if row['case']=='max' else (ctx+128,nxt)
        assert expected==(int(row['context']),int(row['free0']))
        checks+=1
assert checks==12
print('PASS: 6 original maxima and 6 adjacent rejections agree with phase 0B')
PY
