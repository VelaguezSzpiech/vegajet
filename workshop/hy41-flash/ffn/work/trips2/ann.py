import subprocess,sys,re
code={}
import glob
od=glob.glob('/opt/rocm-6.4.1/llvm/bin/llvm-objdump')[0]
for l in subprocess.run([od,'-d',sys.argv[1]],capture_output=True,text=True).stdout.splitlines():
    m=re.match(r'\s+(\S.*?)\s*//\s*([0-9A-F]+):',l)
    if m: code[int(m[2],16)]=m[1]
for l in open(sys.argv[2]):
    l=l.strip(); print(l+'\t'+code.get(int(l.split()[1],16),'?'))
