#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU only, before coordinator admission. Not a substitute for kernel gates."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys


def check(folder):
    root = Path(__file__).resolve().parents[1]
    backend = (root/'core/ds41_iq1m_kfd_backend.cpp').read_text()
    table = (root/'ops/kernels/hsaco_gates.txt').read_text().splitlines()
    gated = {line.split()[0] for line in table if line.strip() and not line.startswith('#')}
    modules = re.findall(r'"(\w+\.hsaco)"',backend.split('kModules[] = {')[1].split('};')[0])
    required = {'kfd_memcpy_u32','vj_ds41_iq1m_act_quant'}
    for t in ('iq1s','iq1m','iq2xxs','iq2xs','iq2s'):
        for part in ('gu','down'):
            for k in ('m1','m1_f32','batch'):
                required.add(f'vj_ds41_iq1m_{part}_{k}_{t}')
    for t in ('q5k','q5k_gu','q8_0','bf16','q5k_f32','q5k_gu_f32','q8_0_f32'):
        required.add('vj_ds41_iq1m_dense_'+t)
    if (folder/'vj_ds41_iq1m_prefill_pair.hsaco').exists():
        modules.append('vj_ds41_iq1m_prefill_pair.hsaco')
        required.add('vj_ds41_iq1m_prefill_pair')
    if (folder/'vj_ds41_iq1m_radix.hsaco').exists():
        modules.append('vj_ds41_iq1m_radix.hsaco')
        required.update('vj_ds41_iq1m_'+s for s in ('wave_score','hist','digit','count','emit'))
    if (folder/'vj_ds41_iq1m_compact.hsaco').exists():
        modules.append('vj_ds41_iq1m_compact.hsaco')
        required.update(['vj_ds41_iq1m_compact','vj_ds41_iq1m_gather'])
    for name in ('q5x4','hc8'):
        if (folder/f'vj_ds41_iq1m_prefill_{name}.hsaco').exists():
            modules.append(f'vj_ds41_iq1m_prefill_{name}.hsaco')
            required.add(f'vj_ds41_iq1m_prefill_{name}')
    if (folder/'vj_ds41_iq1m_prepare.hsaco').exists():
        modules.append('vj_ds41_iq1m_prepare.hsaco')
        required.add('vj_ds41_iq1m_prepare')
    if (folder/'vj_ds41_iq1m_peer_post.hsaco').exists():
        modules.append('vj_ds41_iq1m_peer_post.hsaco')
        required.add('vj_ds41_iq1m_peer_post')
    if (folder/'vj_ds41_iq1m_csa_f32.hsaco').exists():
        modules.append('vj_ds41_iq1m_csa_f32.hsaco')
        required.add('vj_ds41_iq1m_csa_f32')
    if (folder/'vj_ds41_hc_pre_v2.hsaco').exists():
        modules.append('vj_ds41_hc_pre_v2.hsaco')
        required.add('vj_ds41_hc_pre_v2')
    if (folder/'vj_ds41_iq1m_index.hsaco').exists():
        modules.extend(['vj_ds41_ikey_mx4.hsaco','vj_ds41_iq1m_index.hsaco'])
        required.update(['vj_ds41_idx_score_mx4','vj_ds41_idx_select','vj_ds41_rope_tail'])
    files = {}
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest,size,name = line.split()
        if name in files:
            raise ValueError('duplicate manifest '+name)
        files[name] = (digest,int(size))
    seen = set()
    for name in modules:
        path = folder/name
        data = path.read_bytes()
        if (hashlib.sha256(data).hexdigest(),len(data))!=files.get(name):
            raise ValueError('manifest '+name)
        symbols = subprocess.check_output(['readelf','--wide','--dyn-syms',str(path)],text=True)
        funcs = set(re.findall(r' FUNC +GLOBAL +\w+ +\d+ +(\w+)\s*$',symbols,re.M))
        kd = set(re.findall(r' OBJECT +GLOBAL +\w+ +\d+ +(\w+)\.kd\s*$',symbols,re.M))
        if not kd or kd-funcs or kd-gated or kd&seen:
            raise ValueError((name,kd-funcs,kd-gated,kd&seen))
        seen.update(kd)
    if required-seen:
        raise ValueError('missing symbols '+str(required-seen))
    print('PASS CPU manifest, symbols and gates:',len(modules),'modules,',len(required),'required kernels')


if __name__=='__main__':
    check(Path(sys.argv[1]))
