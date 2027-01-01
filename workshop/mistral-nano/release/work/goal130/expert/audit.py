from pathlib import Path
import re, subprocess,hashlib
assert 'PASS' in Path('cpu.log').read_text() and 'PASS' in Path('paircpu.log').read_text()
assert 'PASS' in Path('upcpu.log').read_text()
for f in ['probe','pairbench','upbench']:
 for mode in (0,31):
  result=subprocess.run(['./'+f,'none','/dev/stdin','--cpu'],input=mode.to_bytes(4,'little'),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  assert result.returncode and b'capture width' in result.stderr
print('PASS: 6 invalid CPU samples rejected before loading')
for f in ['rowdown8','rowdown4']:
 actual=Path(f+'.co').read_bytes()
 assert actual==Path('../modules/long20_'+f+'.co').read_bytes()
 print('PASS deployed',f,hashlib.sha256(actual).hexdigest())
for f,n in [('card-up',14),('card-expert',7),('card-pair',4)]:
 p=Path('../'+f+'.log')
 if not p.exists():continue
 s=p.read_text()
 assert 'cards released in ' in s and ', 0 errors' in s and 'heat pause_ms=0.0' in s
 good=[l for l in s.splitlines() if l.startswith('PASS ')]
 assert len(good)==n and all('pairs=41' in l for l in good)
 print('PASS',f,n,'cases',sum(int(re.search(r'bytes=(\d+)',l)[1]) for l in good),'bytes per comparison')
