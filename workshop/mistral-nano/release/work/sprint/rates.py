from pathlib import Path
elapsed=paused=0
for f in sorted(Path('.').glob('read[123].log')):
 for l in f.read_text().splitlines():
    if l.startswith('READ '):
        _,a,b,c,p=l.split()
        if int(b) in (16384,65536,131072,249984):
            time=elapsed+float(c);cool=paused+float(p)/1e3
            print(b,round(time,3),round(cool,3),round(int(b)/time,1),round(int(b)/(time-cool),1))
    if l.startswith('SAVED '):
        elapsed+=float(c);paused+=float(p)/1e3
