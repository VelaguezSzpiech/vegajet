"""Mutation tests for the actual same-process recovery logs."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import check
w=check.W/'live'
raw=(w/'final.log').read_text()
retry=(w/'retry.log').read_text()
samples=list(map(json.loads,(w/'final.jsonl').read_text().splitlines()))
orig,fail=check.check(raw,samples)
assert fail==['first attempt T2 failed'] and 'turn2' not in orig
ok,fail=check.check(raw,samples,retry)
assert not fail and ok['initial_turn2']['verdict']=='FAIL'
assert ok['turn2']['first_record']==39 and ok['turn2']['visible_lanes']==0 and ok['turn1']['visible_lanes']==8
assert orig['interleave']==ok['interleave']
for t in (1,2):
    vals=json.loads((w/f'turn{t}.json').read_text())
    assert all(v==ok[f'turn{t}'][k] for k,v in vals.items())
def rejects(a=raw,b=retry,s=samples):
    try: bad=check.check(a,s,b)[1]
    except (ValueError,TypeError,KeyError,IndexError):return
    assert bad, 'mutant accepted'
rejects(b=retry.replace(check.TRUNCATED,'another error',1))
rejects(b=retry.replace('client_pass 10','client_pass 9'))
rejects(b=retry.replace('"rc": 1','"rc": 0',1))
rejects(b=retry.replace('"turn": 2','"turn": 1',1))
rejects(b=retry.replace('CLIENT ','REMOVED ',1))
rejects(a=raw.replace('stream prefill start','other start'))
rejects(a=raw.replace('INTERLEAVE True','INTERLEAVE False'))
rejects(a=raw.replace('true, true','true, false',1))
rejects(s=samples[:10])
for key,value,idx in [('sent_ns',1,38),('done_ns',1,38),('id',38,39),('prompt',250007,39),
                      ('generated',64,42),('finish','stop',42),('decode_ms',0,42),('accepted',0,42),
                      ('sent_ns',1,42),('prefill_ms',181,0)]:
    lines=raw.splitlines()
    for i,line in enumerate(lines):
        if line.startswith('NANO_METRICS '):
            r=json.loads(line.split(' ',1)[1])
            if r['id']==idx or (not idx and r['id']>=39):
                assert r[key]!=value
                r[key]=value
                lines[i]='NANO_METRICS '+json.dumps(r)
    rejects(a='\n'.join(lines))
print('PASS original failure retained, separate resumed cohort, both scores identical, 19 invalid log variants rejected')
