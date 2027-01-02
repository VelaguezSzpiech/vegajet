import subprocess,collections,re
O='/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump'
K='attn_down:attn_down moe:moe_down multi:gemv_set_m multi:gemv_set_m_f32 multi:stage1_m multi:stage2_m overlap:down_mix overlap:up_lat stage1:stage1'
def ops(d,f,k):
    c=collections.Counter()
    for l in subprocess.run([O,'-d','--no-show-raw-insn','--disassemble-symbols=vj_m5n_'+k,f'{d}/vj_m5n_{f}.co'],capture_output=True,text=True).stdout.splitlines():
        if l.startswith('\t'):
            o=re.sub(r'_(e32|e64|sdwa|dpp)$','',l.split()[0]); o=o.replace('fmac','fma').replace('v_subrev','v_sub')
            if re.search(r'_(f32|f16|i8)\b|_f32_',o) or 'dot4' in o: c[o]+=1
            if o.startswith('ds_read') or o.startswith('ds_write') or o.startswith(('global_store','s_barrier')): c[re.sub('_dword.*','',o) if 0 else o]+=1
    return c
for p in K.split():
    f,k=p.split(':'); a,b=ops('g1',f,k),ops('g2',f,k)
    print(k,{o:(a[o],b[o]) for o in sorted(set(a)|set(b)) if a[o]!=b[o]})
