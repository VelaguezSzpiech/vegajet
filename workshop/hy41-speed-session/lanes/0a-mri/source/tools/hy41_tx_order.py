#!/usr/bin/env python3
"""hy41_tx_order.py FILE.s KERNEL...: no load may be reachable after a store to another card (global_store_dwordx4 ... glc slc). Follows branches."""
import re, sys
text = open(sys.argv[1]).read(); bad = 0
for name in sys.argv[2:]:
    m = re.search(r'^([0-9a-f]+) <%s>:\n(.*?)(?=^[0-9a-f]+ <|\Z)' % re.escape(name), text, re.S | re.M)
    if not m: print("FAIL no kernel", name); bad = 1; continue
    ins = []
    for l in m[2].splitlines():
        a = re.search(r'//\s*([0-9A-F]+):', l)
        if a: ins.append((int(a[1], 16), l.split('//')[0].strip(), l))
    at = {a: i for i, (a, _, _) in enumerate(ins)}; base = int(m[1], 16)
    peer = [i for i, (_, t, _) in enumerate(ins) if t.startswith('global_store_dwordx4') and 'glc' in t and 'slc' in t]
    seen, todo, hit = set(), [i + 1 for i in peer], []
    while todo:
        i = todo.pop()
        if i in seen or i >= len(ins): continue
        seen.add(i); a, t, l = ins[i]
        if re.match(r's_(load|buffer_load)|global_load|flat_load|scratch_load', t): hit.append(t)
        if t.startswith('s_setpc') or t.startswith('s_swappc'): hit.append('indirect jump'); continue
        if t.startswith('s_endpgm'): continue
        b = re.search(r'<%s\+0x([0-9a-f]+)>' % re.escape(name), l)
        if t.startswith(('s_branch', 's_cbranch')):
            if not b or base + int(b[1], 16) not in at: hit.append('unknown branch ' + t); continue
            todo.append(at[base + int(b[1], 16)])
            if t.startswith('s_branch'): continue
        todo.append(i + 1)
    ok = len(peer) == 2 and not hit; bad |= not ok
    print("PASS" if ok else "FAIL", name, len(peer), "peer stores,", len(hit), "loads reachable after them", hit[:3])
sys.exit(bad)
