# forms.py NEW.s KNOWN.s... : instruction forms (opcode + modifiers, constants on packed operands) of NEW that no KNOWN kernel uses. KNOWN = kernels whose results were compared on a card.
import re,sys,collections
def forms(f):
    c={}
    for l in open(f):
        m=re.match(r'\s+([vsdgbf]\w+)\s*(.*?)\s*//',l)
        if not m: continue
        o,x=m[1],m[2]
        mods=re.findall(r'(op_sel(?:_hi)?:\[[^]]*\]|neg_\w+:\[[^]]*\]|quad_perm|row_(?:sh[lr]|ror|bcast|mirror|half_mirror)(?::15|:31)?|wave_\w+|row_mask:0x[0-9a-e]\b|bank_mask:0x[0-9a-e]\b|clamp|mul:\d|div:\d|dst_sel:\w+|dst_unused:\w+|src\d_sel:\w+)',x)
        if o.startswith('v_pk') or 'mix' in o:
            a=[y.strip() for y in re.sub(r'op_sel.*|neg_.*|clamp','',x).split(',')]; mods+=['const%d'%i for i,y in enumerate(a) if i and re.match(r'-?[\d.]',y)]
        k=o+' '+' '.join(mods); c.setdefault(k,[0,l.split('//')[0].strip()]); c[k][0]+=1
    return c
new=forms(sys.argv[1]); known={}
for f in sys.argv[2:]:
    for k in forms(f): known.setdefault(k,f.split('/')[-1])
bad=[(k,v) for k,v in new.items() if k not in known]
for k,v in bad: print(f'{v[0]:3d} x {k}   e.g. {v[1]}')
print(len(new),'forms,',len(bad),'never seen in a known kernel'); sys.exit(bool(bad))
