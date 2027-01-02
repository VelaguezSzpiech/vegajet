from pathlib import Path
import csv,html,zipfile,hashlib
from collections import defaultdict
p=Path(__file__).absolute().parents[1]
root=Path('/srv/dev-bulk/builds/hy41')
v=root/'phase1-1229/v3'
t=v/'telemetry'
report=p/'PHASE1B-HANDOFF.md'
def read(name):
    with (t/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def table(rows):
    return '<div><table>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
page=['''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>HY4.1 · Four-chat diagnostics</title>
<style>body{margin:4vw auto;max-width:1060px;padding:0 4vw;background:#f5f7f8;color:#182b3c;font:16px/1.6 system-ui}h1,h2{line-height:1.2;letter-spacing:-.03em}h2{border-top:1px solid #bdcbd3;padding-top:24px;margin-top:36px}div{overflow:auto}table{width:100%;border-collapse:collapse;font:14px/1.5 system-ui;font-variant-numeric:tabular-nums;white-space:nowrap}td{padding:9px;text-align:right;border-bottom:1px solid #dae2e5;background:white}td:first-child{text-align:left}tr:first-child td{background:#153853;color:white}p{overflow-wrap:anywhere;max-width:91ch}summary{cursor:pointer;color:#08665c;font-weight:bold;padding:10px}details{border-bottom:1px solid #bdcbd3}svg{width:100%}small{color:#546c7c}strong{color:#9a411c}</style><small>VEGAJET &nbsp; / &nbsp; TP3 &nbsp; / &nbsp; PARTIAL TELEMETRY &nbsp; / &nbsp; CLOSED</small>''']
lines=report.read_text().splitlines()
while lines:
    l=lines.pop(0)
    if not l:continue
    if l.startswith('|'):
        rows=[l]
        while lines and lines[0].startswith('|'):rows.append(lines.pop(0))
        page.append(table([[s.strip() for s in r.strip('|').split('|')] for r in rows if not r.startswith('|---')]))
    elif l.startswith('# '):page.append('<h1>'+html.escape(l[2:])+'</h1>')
    elif l.startswith('## '):
        page.append('<h2>'+html.escape(l[3:])+'</h2>')
        if l.startswith('## Thermal'):
            a=[r for r in read('pulses') if r['run']=='replicated-Q5']
            start=int(a[0]['sample_ns'])
            def x(r):return (int(r['sample_ns'])-start)/1e9/2.7
            page.append('<small>Elapsed time from first Q5 pulse · orange bands show guard pauses · teal HBM / blue junction °C</small><svg viewBox="0 0 1010 165">')
            for i,r in enumerate(a):
                if r['paused']=='1' and a[i-1]['paused']=='0':left=x(r)
                if (i and r["paused"]=="0" and a[i-1]['paused']=='1') or i==len(a)-1:
                    page.append(f'<rect x="{left:.2f}" width="{x(r)-left:.2f}" height="135" fill="#ffdab6"><title>{(x(r)-left)*2.7:.1f} seconds paused</title></rect>')
            for k,color in [('HBM_C','#068176'),('junction_C','#385eb4')]:
                pts=' '.join(f'{x(r):.1f},{(82-int(r[k]))*3}' for r in a[::10])
                page.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.7"/>')
            for i in range(0,45,5):page.append(f'<text x="{i*60/2.7}" y="154" font-size="13">{i} min</text>')
            page.append('</svg>')
    else:page.append('<p>'+html.escape(l).replace('**','<strong>',1).replace('**','</strong>',1)+'</p>')
    if l.startswith('Striped rank'):
        groups=defaultdict(lambda:defaultdict(dict))
        for r in read('device'):groups[r['run'],r['depth'],r['epoch']][r['label']][r['rank']]=float(r['us'])
        for (run,d,e),labels in groups.items():
            assert all(len(q)==3 for q in labels.values())
            page.append(f'<details><summary>{run} · {d} tokens · epoch {e} · {len(labels)} labels</summary>'+table([['Operation','Rank 0 µs','Rank 1 µs','Rank 2 µs']]+[[k]+[f'{q[str(i)]:,.2f}' for i in range(3)] for k,q in sorted(labels.items(),key=lambda z:-max(z[1].values()))])+'</details>')
h=p/'HY41-telemetry.html'
h.write_text('\n'.join(page))
files={f.name:f for f in [report,h,p/'PHASE1-RESULT.md',p/'PHASE1B.md',p/'phase1.patch',v/'acquisition.log',root/'cert-1229-1229/phase1bq5b-restore.jsonl',root/'cert-1229-1229/phase1bq5b-stage.jsonl']}
for directory,pattern,name in [(t,'*.csv','tables'),(v/'capture','*','capture'),(v/'inputs','[01]-*.json','inputs'),(p/'phase1b','*','phase1b'),(root/'cert-1229-1229/phase1target','server.log','phase1')]:
    for f in directory.glob(pattern):
        if f.is_file():files[name+'/'+f.name]=f
for job in ['74295dbb6d5b4230936750b6975b5139','3f04d2f33d9849f498bff2a5a6eefdc6']:
    for f in (root/'prod').glob('*.'+job+'.log'):files['guards/'+f.name]=f
z=v/'HY41-telemetry.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as a:
    for name,f in files.items():a.write(f,name)
    a.writestr('SHA256SUMS',''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+n+'\n' for n,f in files.items()))
with zipfile.ZipFile(z) as a:
    assert a.testzip() is None
    for line in a.read('SHA256SUMS').decode().splitlines():
        digest,n=line.split('  '); assert hashlib.sha256(a.read(n)).hexdigest()==digest
print(len(files),z.stat().st_size,h.stat().st_size)
