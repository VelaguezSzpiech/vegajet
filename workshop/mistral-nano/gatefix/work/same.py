import subprocess,glob,os,re,sys
O='/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump'
def f(p):
    d={};k=None
    for l in subprocess.run([O,'-d',p],capture_output=True,text=True).stdout.splitlines():
        m=re.match(r'^[0-9a-f]+ <(.+)>:',l)
        if m: k=m[1]; d[k]=[]
        elif l.startswith('\t') and k: d[k].append(re.sub(r'// [0-9A-F]+:','//',re.sub(r'<.*>','',l)))
    return d
n=0
for p in sorted(glob.glob(sys.argv[1]+'/*.co')):
    a,b=f(p),f(sys.argv[2]+'/'+os.path.basename(p))
    for k in a:
        n+=1
        if a[k]!=b.get(k): print(os.path.basename(p),k,len(a[k]),len(b.get(k,[])))
print(n,'kernels compared')
