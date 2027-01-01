import re, sys
t = open(sys.argv[1]).read()
for n in ("loop_h20", "loop_z22", "loop_p3"):
    ins = [(int(a, 16), l.strip()) for l, a in re.findall(r'^\s+(\S.*?)//\s*([0-9A-F]+):', re.search(r'<%s>:\n(.*?)(?=^[0-9a-f]+ <|\Z)' % n, t, re.S | re.M)[1], re.M)]
    dots = [i for i, (_, l) in enumerate(ins) if 'v_dot' in l]; first, last = dots[0], dots[-1]
    br = next(i for i in range(last, len(ins)) if ins[i][1].startswith('s_cbranch'))
    raw = re.search(r'%06X:.*?<%s\+0x([0-9a-f]+)>' % (ins[br][0] & 0xFFFFFF, n), t); start = ins[0][0] + int(raw[1], 16) if raw else ins[0][0]
    v = [l.split()[0] for a, l in ins if start <= a <= ins[br][0] and l.startswith('v_')]; c = {}
    for k in v: c[k] = c.get(k, 0) + 1
    print(n, "vector instructions per token and 32 columns: %.2f" % (len(v) / 16), "products %.2f" % (sum('dot' in k for k in v) / 16), sorted(c.items(), key=lambda e: -e[1])[:12])
