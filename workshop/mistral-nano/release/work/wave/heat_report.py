import time
from pathlib import Path
start=int(Path("save.log").read_text().splitlines()[0].split()[1])
end=int(Path("restore.log").read_text().splitlines()[0].split()[1]) if Path("restore.log").exists() else time.time()
for b,filename in [('0c','log.csv'),('45','log-0000_45_00.0.csv'),('48','log-0000_48_00.0.csv')]:
    with open(Path.home()/'local-ai/run'/filename,'rb') as f:
        f.seek(max(0,f.seek(0,2)-350000))
        rows=[list(map(float,row.split(b','))) for row in f if row.count(b',')==11 and row.split(b',')[0].isdigit() and start<=int(row.split(b',')[0])<=end]
    assert rows
    print(b,len(rows),'peaks J HBM edge W',*[max(x[i] for x in rows) for i in [2,3,1,4]],'MCLK',set(x[6] for x in rows),'J>=88',sum(x[2]>=88 for x in rows),'HBM>=71',sum(x[3]>=71 for x in rows))
