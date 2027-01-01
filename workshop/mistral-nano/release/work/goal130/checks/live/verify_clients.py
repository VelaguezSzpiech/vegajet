"""Check all ten private IDs and tool contents in memory. No client invocation."""
import os,sys
from pathlib import Path
w=Path(__file__).resolve().parents[2]
os.chdir(w.parent/'full')
src=w/'live/clients.py'
context={'__file__':str(src)}
payload=src.read_text().split("if '--check' in sys.argv:")[0]
assert 'subprocess.' not in payload and 'urllib.request.' not in payload
exec(compile(payload,str(src),'exec'),context)
tok=context['tok']
questions=context['questions']
encode=context['encode']
msgs=context['msgs']
with open('../production/fixture/private.bin','rb') as f:
 refs=[context['tokens'](f) for _ in range(10)]
 assert f.read()==b''
assert len(questions)==10
assert all(a[:249984]==refs[0][:249984] for a in refs)
assert len({tuple(a[249984:]) for a in refs})==10
for i,q in enumerate(questions):
 ids=encode(tok,msgs(q),'low')
 assert ids==refs[i],(i,len(ids),len(refs[i]))
print('PASS all ten exact private chat prompts, common 249984 and independent tails, lengths',list(map(len,refs)))
assert len(context['target'])==250034
assert len(encode(tok,msgs(context['tool']),'low'))==32857
print('PASS recall and read prompt IDs')
