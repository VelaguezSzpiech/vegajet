import gzip,re,statistics,pathlib
root=pathlib.Path(__file__).resolve().parents[2]/'mri/1227'
log=gzip.open(root/'raw-log.gz','rt',errors='replace').read()
x=[(int(n),float(t)) for n,t in re.findall(r'reading (\d+) of 980144, ([.\d]+) s',log) if int(n)%64==0]
print('fresh',980144/4415.2025,980144/4417.879,'wait ms/batch',64.2/15315)
for lo,hi in [(940000,959999),(969000,981000),(900000,981000)]:
 p=[(n,t) for n,t in x if lo<=n<=hi]; print(len(p),p[0],p[-1]); n=p[-1][0]-p[0][0];dt=p[-1][1]-p[0][1]; print('tok/s',n/dt,'ms/batch',64000*dt/n,'residual vs PREHOST',64000*dt/n-177.274)
 for (a,t),(b,u) in zip(p,p[1:]):
  if lo==969000: print(a,b,(b-a)//64,round(u-t,2),round((u-t)*64000/(b-a),2))
print(re.findall('PROMPT case .*?980144 tokens, way .*', log))
