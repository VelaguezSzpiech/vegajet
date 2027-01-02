#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Retained response replay and intentionally broken adapter and native records."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parent))
import measure_serial as m
import adapter_timing
import measure_coding as coding

def main(root):
    count=0
    def reject(fn,*args):
        nonlocal count
        try:fn(*args)
        except (ValueError,TypeError):
            count+=1
            return
        raise AssertionError('bad timing evidence accepted')
    folder=root/'code8b0r1'
    raw=(folder/'server.log').read_text()
    pin=(root/'code8b0r1.receipt.sha256').read_text().split()[0]
    pairs=m.timing_records(raw)
    assert [i for i,(_,split) in enumerate(pairs) if split]==[3,5]
    assert len(pairs)==6
    logs=raw.splitlines()
    tags=[q for q,line in enumerate(logs) if '"prompt_tokens"' in line]
    for i,idx in enumerate(tags):
        line=logs[idx]
        turn=m.data(folder/f'turn-{i:03}.json')
        assert m.same(pairs[i][0],dict(prompt_tokens=turn['prompt'],
                         completion_tokens=len(turn['ids']),**turn['timings']))
        start=adapter_timing._STAMP.search(line).start()
        stamp=line[start:start+9]
        for bad in ('',line[:-1],line+'\n'+line[start:],line+' ',line.replace(stamp,'24:01:02 '),
                    line.replace(stamp,stamp+'{"prompt_tokens": 0} '+stamp),
                    line.replace('"prompt_tokens":','"prompt_tokens": 0, "prompt_tokens":'),
                    'unknown native text '+line):
            reject(m.timing_records,raw.replace(line+'\n',bad+'\n',1))
        if start:
            reject(m.timing_records,raw.replace(line+'\n'+logs[idx+1],line+'\n'+logs[idx+1]+'!'))
            reject(m.timing_records,raw.replace(line,line.replace('rows 3:','rows 5:')))
            reject(m.timing_records,raw.replace(line,line.replace('Engram','other')))
    reject(m.timing_records,raw.replace('HY41V2 END ','HY41V2 bogus ',1))
    reject(m.timing_records,raw.replace('HY41V2 BEGIN ','HY41V2 bogus ',1))
    reject(m.load,folder,'0'*64)
    result=coding.block(folder,pin)
    assert result['exact'] and result['ids'] and result['rank_bits']
    assert [t['split_engram_log'] for t in result['measurements']]==[True,False,True]
    reject(coding.report,[result,result])
    reject(coding.report,[dict(result,block=1)])
    reject(coding.report,[dict(result,pack='?'*64)])
    reject(coding.report,[result,dict(result,job='second',block=1,pack=coding.code.RAW_R)])
    report=coding.report([result])
    assert not report['timing_credit'] and not report['screen_blocks_complete'] and report['p95'] is None
    print('PASS 6 adapter / native / wire records including two known log splits and',count,'negatives')
if __name__=='__main__':
    if not __debug__:raise SystemExit('assertions required')
    main(Path(sys.argv[1]))
