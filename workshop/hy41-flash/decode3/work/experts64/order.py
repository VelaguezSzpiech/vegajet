# order.py MODULE KERNEL...   order of scalar loads (L words), waits on them (w) and vector work (number) in the inner loop
import subprocess,sys,re
for k in sys.argv[2:]:
    t=subprocess.run(['/opt/rocm/llvm/bin/llvm-objdump','-d','--no-show-raw-insn','--disassemble-symbols=vj_hy41_pre_'+k,sys.argv[1]],capture_output=True,text=True).stdout.split('\n')
    o=[];n=0;d=0
    for s in t:
        x=s.split('//')[0].split()
        if not x: continue
        a=x[0]
        if a.startswith('v_'): n+=1; continue
        q=None
        if a.startswith('s_load_dwordx'): q='L'+a[13:]
        elif a.startswith('ds_read'): q='D'
        elif a=='s_waitcnt': q='w('+''.join(re.findall(r'(vm|lgkm)cnt\((\d+)\)'," ".join(x)).__str__().replace("'","").replace(' ','')).replace('lgkm,','k')+')'
        elif a.startswith('global'): q='G'
        if q:
            if n: o.append(str(n)); n=0
            o.append(q)
    m=len(o)//2; print(k,'\n  ',' '.join(o[m:m+70]))
