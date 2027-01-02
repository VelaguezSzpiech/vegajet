# where.py TIMELINE FILE.s [N]: where wave 0 of each group spends its time (SIM_TL output); N most expensive instructions
import re, sys, collections
code = {}; order = []
for l in open(sys.argv[2]):
    m = re.match(r'\s+(\S+)\s*(.*?)\s*// ([0-9A-F]{12}):', l)
    if m: a = int(m.group(3), 16); code[a] = (m.group(1), m.group(2)); order.append(a)
last = {}; t = collections.Counter(); n = collections.Counter(); first = {}; end = {}
for l in open(sys.argv[1]):
    g, pc, s, e = l.split(); g = int(g); pc = int(pc, 16); s = float(s); e = float(e)
    if g in last: p, ps = last[g]; t[p] += s - ps; n[p] += 1
    else: first[g] = s
    last[g] = (pc, s); end[g] = e
G = len(first); tot = sum(t.values())
print(f'{G} groups, mean life {tot/G/1725:.1f} us, first start {min(first.values())/1725:.1f}, last start {max(first.values())/1725:.1f}, ends {min(end.values())/1725:.1f} to {max(end.values())/1725:.1f}')
off = min(t) - min(order) if min(t) not in code else 0
kind = collections.Counter(); kn = collections.Counter()
for p in t:
    o = code.get(p - off, ('?', ''))[0]
    k = 'valu' if o[0] == 'v' else 'lds' if o.startswith('ds') else 'mem' if o.startswith(('glo', 'buf')) else 'nop' if o == 's_nop' else o if o.startswith(('s_wait', 's_barr')) else 'smem' if o.startswith('s_load') else 'branch' if 'branch' in o else 'salu'
    if o == 's_waitcnt': k += ' ' + re.sub(r'\(\d+\)', '', code[p - off][1])
    kind[k] += t[p]; kn[k] += n[p]
for k, v in kind.most_common(): print(f'  {k:28} {v/tot*100:5.1f} %  {v/G/1725:6.2f} us  {kn[k]/G:7.0f} per wave')
print('blocks of 0x200 bytes:')
b = collections.Counter(); bn = collections.Counter()
for p in t: b[(p-off)//512] += t[p]; bn[(p-off)//512] += n[p]
for k in sorted(b):
    if b[k] > .01*tot: print(f'  {k*512:#x} {b[k]/G/1725:6.2f} us {bn[k]/G:6.0f} instr')
print('dearest:')
for p, v in t.most_common(int(sys.argv[3]) if len(sys.argv) > 3 else 25): print(f'  {p-off:#x} {v/G/1725:6.2f} us {n[p]/G:6.1f}x {" ".join(code.get(p-off, ("?","")))[:80]}')
