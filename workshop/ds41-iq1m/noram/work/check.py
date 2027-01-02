import re,subprocess,glob,sys
from tokenizers import Tokenizer; from problems import P
t=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json')
def run(code): # no network, read-only system, no home, 10 s
    try: r=subprocess.run(['bwrap','--unshare-all','--die-with-parent','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--proc','/proc','--dev','/dev','--tmpfs','/tmp','--chdir','/tmp','timeout','10','/usr/bin/python3','-I','-c',code],capture_output=True,text=True,timeout=20); return r.returncode==0,(r.stderr.strip().splitlines() or [''])[-1][:90]
    except subprocess.TimeoutExpired: return False,'timeout'
if sys.argv[1:]==['self']: print(run('assert 1+1==2'),run('assert 1+1==3'),run('import socket;socket.create_connection(("1.1.1.1",53),2)')); sys.exit()
for arm in('full','k83','giga'):
    c=m=n=0; bad=[]
    for name,_,ok in P:
        try: v=open(f'answers/{arm}@{name}.ids').read().split()
        except FileNotFoundError: continue
        n+=1; ended,np=int(v[0]),int(v[1]); s=t.decode([int(x) for x in v[2+np:]])
        if name[0]=='c':
            b=re.search(r'```(?:python)?\n(.*?)(?:```|$)',s,re.S); g,why=run((b[1] if b else s)+'\n'+ok); c+=g
        else:
            a=re.findall(r'Answer:\D{0,12}?(-?\d[\d,]*(?:\.\d+)?)',s.replace('*','').replace('$','')); g=bool(a) and float(a[-1].replace(',',''))==ok; why=f'said {a[-1] if a else None}, right {ok}'; m+=g
        if not g: bad.append(f'{name}: {why}{"" if ended else " (cut off)"}')
    print(f'{arm}: {n} answered, code {c}/10, maths {m}/10 | wrong:',bad)
