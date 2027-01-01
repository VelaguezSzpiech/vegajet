# Which product was fused into which sum: old vs new. Shape of each FP op, leaves = the producing opcode and dword of the load.
import subprocess,re,collections
O='/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump'
def regs(o):
    o=o.strip().strip('|').lstrip('-').strip('|')
    m=re.match(r'^([vs])\[(\d+):(\d+)\]$',o)
    if m: return [m[1]+str(i) for i in range(int(m[2]),int(m[3])+1)]
    return [o] if re.match(r'^[vs]\d+$',o) else []
FP=re.compile(r'v_(fma|fmac|mac|mad|mul|add|sub|subrev)_f32')
def shapes(d,f,k,depth):
    out=subprocess.run([O,'-d','--no-show-raw-insn','--disassemble-symbols=vj_m5n_'+k,f'{d}/vj_m5n_{f}.co'],capture_output=True,text=True).stdout
    env={}; c=collections.Counter()
    def tag(o,dep):
        neg='-' if o.strip().startswith('-') else ''
        r=regs(o)
        if not r: return o.strip()
        t=env.get(r[0],('in',))
        return neg+show(t,dep)
    def show(t,dep):
        if t[0]!='fp': return t[0]
        if dep==0: return 'FP'
        return t[1]+'('+','.join(sorted([show(x,dep-1) if isinstance(x,tuple) else x for x in t[2]]))+(';'+(show(t[3],dep-1) if isinstance(t[3],tuple) else str(t[3])) if t[3] is not None else '')+')'
    for l in out.splitlines():
        if not l.startswith('\t'): continue
        l=l.split('//')[0].strip(); op,_,rest=l.partition(' ')
        a=[x.strip() for x in re.split(r',(?![^\[]*\])',rest)] if rest else []
        if a: a[-1]=a[-1].split(' ')[0]
        if not a or op.startswith(('s_','global_store','ds_write','flat_store')): continue
        def val(o):
            r=regs(o); return env.get(r[0],('in',)) if r else (o,)
        if FP.match(op):
            b=re.sub(r'_(e32|e64|sdwa|dpp)$','',op); s=[val(x) for x in a[1:]]
            if 'fmac' in b or 'mac' in b: t=('fp','fma',s[:2],val(a[0]))
            elif 'fma' in b or 'mad' in b: t=('fp','fma',s[:2],s[2])
            else: t=('fp',b[2:5],s[:2],None)
            c[show(t,depth)]+=1; env[a[0]]=t; continue
        r=regs(a[0]); base=re.sub(r'_(e32|e64|sdwa|dpp)$','',op)
        if base=='v_mov_b32' and len(a)>1: env[a[0]]=val(a[1]); continue
        ld=op.startswith(('global_load','flat_load','ds_read'))
        for i,x in enumerate(r):
            src=''
            if base in('v_lshlrev_b32','v_and_b32') and len(a)>2: src=':'+'/'.join(sorted(show(val(y),0) for y in a[1:3]))
            env[x]=(('mem' if ld else base)+src+(('.%d'%(i%2) if ld else '')),)
    return c
import sys
for p in 'multi:gemv_set_m_f32 multi:gemv_set_m multi:stage1_m stage1:stage1 multi:stage2_m moe:moe_down overlap:down_mix overlap:up_lat attn_down:attn_down'.split():
    f,k=p.split(':')
    for dep in (1,2):
        a,b=shapes('g1',f,k,dep),shapes('g2',f,k,dep); print(k,'depth',dep,'ops',sum(a.values()),sum(b.values()),'only old',list((a-b).items())[:8],'only new',list((b-a).items())[:8])
