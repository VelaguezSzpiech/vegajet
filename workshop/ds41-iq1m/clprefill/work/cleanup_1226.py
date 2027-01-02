"""cleanup_1226.py [do]: removes regenerable launch lists (.tsv, .tsv.buf) and object files of my OLD builds; .out, .err, .log, commit, programs and modules stay. First writes size, sha256 and path of every file to cleanup_1226.txt."""
import hashlib, os, subprocess, sys
T='/srv/dev-bulk/builds/ds41-iq1m-clprefill/'; L=[]
def take(d,ends):
    assert os.path.realpath(T+d)==T+d
    for r,_,fs in os.walk(T+d):
        for f in fs:
            p=os.path.join(r,f)
            if not os.path.islink(p) and f.endswith(ends): L.append((d,p))
for d in ('m1/order','m2/order','draft1/ll','draft2/ll','dm1/list','longctx/ll','longctx/run5','longctx/sub'): take(d,('.tsv','.tsv.buf'))
for d in ('draft1/list','draft1/ln','draft1/lb','dm1/list','p1/list','p2/list'): take(d,('.o','.a'))
by={}
for d,p in L: x=by.setdefault(d,[0,0]); x[0]+=1; x[1]+=os.path.getsize(p)
for d,(n,s) in by.items(): print(f'{d}: {n} files, {s/2**20:.0f} MiB')
print('together',len(L),round(sum(s for _,s in by.values())/2**30,2),'GiB; hard links:',sum(os.stat(p).st_nlink>1 for _,p in L))
if sys.argv[1:]==['do']:
    here=os.path.dirname(os.path.abspath(__file__))
    with open(here+'/cleanup_1226.txt','x') as o:
        for d,p in L: o.write(f'{os.path.getsize(p)}  {hashlib.file_digest(open(p,"rb"),"sha256").hexdigest()}  {p}\n')
    assert subprocess.run(['pgrep','-f','ds41-iq1m-clprefill/'],capture_output=True).returncode, 'something runs from this folder'
    for d,p in L: os.remove(p)
    print('removed',len(L))
