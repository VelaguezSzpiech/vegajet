from pathlib import Path
import subprocess,time
for bdf,file in [('0c','log.csv'),('45','log-0000_45_00.0.csv'),('48','log-0000_48_00.0.csv')]:
    rows=[list(map(float,l.split(','))) for l in subprocess.check_output(['tail','-n','6000',str(Path.home()/'local-ai/run'/file)],text=True).splitlines() if l.count(',')==11]
    for name,start,end in [('first',1798459789,1798460390),('retry',1798460391,1798461038),('shared',1798461099,time.time())]:
        r=[x for x in rows if start<=x[0]<=end]
        if not r: continue
        print(bdf,name,len(r),'max edge junction hbm W vrgfx vrsoc vrmem rpm',*[max(x[i] for x in r) for i in [1,2,3,4,8,9,10,11]],'counts J>=82, M>=69',sum(x[2]>=82 for x in r),sum(x[3]>=69 for x in r))
        if name=='retry':
            for i,limit in [(2,82),(3,69)]:
                hits=[x for x in r if x[i]>=limit]
                if hits: print('first and last',*[time.strftime('%T',time.localtime(x[0])) for x in (hits[0],hits[-1])])
