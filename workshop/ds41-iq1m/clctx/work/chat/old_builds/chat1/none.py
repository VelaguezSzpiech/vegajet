"""none.py STAGING.tsv NEW.tsv: every line equal (addresses and marks by order of appearance); lines "host access" (what the processor writes in its own memory) are counted apart. .buf: equal without the size of the buffer."""
import sys,re,importlib.util
src=open('/srv/dev-bulk/builds/ds41-iq1m-clctx/chat1/lists.py').read().split('(a,x),(b,y)')[0]; exec(src)
a,b=[norm(f,False)[0] for f in sys.argv[1:3]]; host=sum(p!=q for p,q in zip(a,b) if p[0]==q[0]=='host'); d=sum(p!=q for p,q in zip(a,b) if not p[0]==q[0]=='host')
def buf(f): return [[':'.join(v for i,v in enumerate(x.split(':')) if i not in(1,4)) if ':' in x else x for x in l.rstrip('\n').split('\t')] for l in open(f+'.buf')]
u,v=buf(sys.argv[1]),buf(sys.argv[2]); e=sum(p!=q for p,q in zip(u,v)); ok=len(a)==len(b) and not d and len(u)==len(v) and not e
print('PASS' if ok else 'FAIL',f'{len(a)} and {len(b)} lines: {d} launches, copies or waits differ, {host} host line; reads and writes of {len(u)} launches: {e} differ'); 
if e: print([(p,q) for p,q in zip(u,v) if p!=q][0])
