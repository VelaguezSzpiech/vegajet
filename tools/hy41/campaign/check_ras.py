#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the actual outer rank sampler on files including malformed counters."""
import copy
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
import telemetry as t

def run(root):
    h=root/'hwmon/hwmon0'
    h.mkdir(parents=True)
    (root/'ras').mkdir()
    for name,value in [('unique_id',t.DEVICES[0][1]),('pp_dpm_sclk','8: 1725Mhz *'),
                       ('pp_dpm_mclk','3: 1140Mhz *')]:
        (root/name).write_text(value+'\n')
    (h/'power1_cap').write_text('200000000\n')
    for i,name in enumerate(['edge','mem','junction']):
        (h/f'temp{i}_label').write_text(name+'\n')
        (h/f'temp{i}_input').write_text('44000\n')
    valid={b:'ue: 0\nce: 0\n'+('de: 0\n' if b=='umc' else '') for b in t.BLOCKS}
    files={b:root/'ras'/f'{b}_err_count' for b in valid}
    for b,f in files.items():f.write_text(valid[b])
    a=t.rank(root)
    sample=dict(cards=[dict(copy.deepcopy(a),uid=k) for _,k in t.DEVICES])
    assert t.clean(sample)
    count=0
    for b,f in files.items():
        ref=valid[b]
        cases=['',ref+'\n','ue: 1\n'+ref, ref+'ue: 3\n','ce: 1\n'+ref,ref+'de: 0\n',
               ref.replace('ce: 0\n',''),ref.replace('ue: 0\n',''),ref+'x',
               ref.replace('ue: 0','ue: -1'),ref.replace('ue: 0','preue: 0'),
               ref.replace('ue: 0','ue: 0x10'),ref.replace('ue: 0','ue:\n0'),
               ref.replace('ue: 0','ue: 0\r'),ref.replace('ue: 0','ue: ٠'),
               ref.replace('ce: 0',f'ce: {1<<64}'),ref.replace('ce: 0','ce: 0\0')]
        if b=='umc': cases+=['de: 1\n'+ref,ref.replace('de: 0\n','')]
        for v in cases:
            f.write_text(v)
            try:t.rank(root)
            except ValueError:count+=1
            else:raise AssertionError((b,v))
        f.write_text(ref)
        # Nonzero counters are recorded. Only correctable errors may be clean.
        for key in a['errors'][b]:
            m=copy.deepcopy(sample)
            m['cards'][1]['errors'][b][key]=1
            assert t.clean(m) is (key=='ce')
            for invalid in (-1,True,'0',0.0,1<<64):
                m['cards'][1]['errors'][b][key]=invalid
                assert not t.clean(m)
                count+=1
    assert t.rank(root)==a
    (h/'temp3_label').write_text('mem\n')
    (h/'temp3_input').write_text('48000\n')
    try:t.rank(root)
    except ValueError:count+=1
    else:raise AssertionError('duplicate label accepted')
    for cards in ([],sample['cards'][1:],sample['cards'][::-1],[a,a,a],['a']*3):
        assert not t.clean(dict(cards=cards))
        count+=1
    print(json.dumps(dict(raw_and_decoded_rejections=count,blocks=list(valid),devices=3,live=False)))

if __name__=='__main__':
    if not __debug__: raise SystemExit('assertions required')
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as tmp:run(Path(tmp))
