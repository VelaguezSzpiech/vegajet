# Full-slice fallthrough path, no backedges. Track the first source use of
# each glc slc weight tuple, not the vmcnt or an unrelated activation read.
import glob,re,sys
sys.path.insert(0,'work/tools')
import vj_strict_gate as g
for path in sorted(glob.glob('logs/*.isa')):
    for kernel in re.split(r'^\w+ <(vj_verify_\w+)>:',open(path).read(),flags=re.M)[1:]:
        if '\n' not in kernel:
            print(kernel,end=': ');continue
        pending={}; hits={}
        lines=kernel.splitlines()
        # Wide W4 layout puts consume before the producer, reached by s_branch.
        if 'glc slc' in kernel and kernel.index('glc slc') > kernel.index('v_dot4'):
            j=next(j for j,s in enumerate(lines) if 'glc slc' in s)
            end=next(k for k in range(j,len(lines)) if 's_branch ' in lines[k])
            target=int(lines[end].split('+0x')[1].split('>')[0],16)+int(next(s.split('//')[1].split(':')[0] for s in lines if '//' in s),16)
            first=next(k for k,s in enumerate(lines) if f'{target:012X}:' in s)
            lines=lines[j:end+1]+lines[first:j]
        for i,line in enumerate(lines):
            if '//' not in line: continue
            inst=line.split('//')[0].strip().split(None,1)
            if len(inst)!=2: continue
            op,ops=inst; args=g._split_operands(ops)
            dst=[] if g._is_no_dest_op(op) else g._expand_regs(args[0]); src=g._expand_regs(ops if not dst else ','.join(args[1:]))
            for r in src:
                if r in pending: hits.setdefault(pending[r],i-pending[r][0])
            for r in dst:
                pending.pop(r,None)
                if op.startswith('buffer_load') and 'glc slc' in ops: pending[r]=(i,'x4' if 'x4' in op else 'sc')
        print(' '.join(t+'='+str(d) for (i,t),d in sorted(hits.items())))
