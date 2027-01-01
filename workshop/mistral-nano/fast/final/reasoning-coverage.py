"""Preserve the completion denominator and per-request visible rates in both tests."""
from pathlib import Path
w=Path(__file__).absolute().parent
b=w.parent
def cols(s):return [z.strip()for z in s.strip().strip('|').split('|')]
rows=[]
lines=[
 '## Answer completion and visible throughput with reasoning','',
 'MEASURED. Fast uses only matched completed pairs for the mean number of thought tokens and visible tokens per second. Its code and edit tasks have a 1,536-token limit at 8K and 250K and 820 at 1M. The experimental ten-slot table uses every submitted answer through the cap or completion for those two statistics. Its limit is 732 tokens. The complete-pair timing comparison above uses only prompts that finished on both sides in both tests.','',
 '| Service | Prefix | C | Completed off → on | Submitted per setting | Pairs | Mean hidden tokens off → on | Visible tok/s off → on |',
 '|---|---|---:|---|---:|---:|---:|---:|']
for row in (b/'path-a/TTA.md').read_text().splitlines():
 if not row.startswith(('fast |','turbo |','max |')):continue
 p,n,c,k,tokens,answer,start,end,visible,raw=cols(row)
 count=max(int(c),2)
 caps_off,caps_on={(4,8192):(1,0),(4,249984):(1,1),(1,1047552):(1,0),(2,1047552):(1,0)}.get((int(c),int(n)),(0,0))
 assert count-caps_off-caps_on==int(k)
 rows.append(({'fast':'Fast Q8','turbo':'Fast Turbo','max':'Fast Max'}[p],n,c,f'{count-caps_off} → {count-caps_on}',count,k,tokens.split(' (')[0],visible.split(' (')[0]))
assert sum(int(x[5]) for x in rows)==15 and sum(x[4] for x in rows)==20
for row in (b/'swarm4/Scoreboard.md').read_text().split('## Default and explicit opt-in reasoning')[1].split('## Target and transport')[0].splitlines():
 if not row.startswith('Staged '):continue
 p,n,c,complete,k,tokens,first,end,visible=cols(row)
 rows.append((p,n,c,complete,c,k,tokens,visible))
assert len(rows)==20
for p,n,c,complete,count,k,tokens,visible in rows:
 limit={'8192':'8K','8160':'8K','249984':'250K','1047552':'1M'}[n]
 lines.append(f'| {p} | {limit} | {c} | {complete} | {count} | {k} | {tokens} | {visible} |')
(w/'Reasoning.md').write_text('\n'.join(lines)+'\n')
