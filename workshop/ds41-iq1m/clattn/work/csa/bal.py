# bal.py TIMELINE: end of each group against its number of instructions
import sys, collections
import numpy as np
end = {}; n = collections.Counter()
for l in open(sys.argv[1]):
    g, pc, s, e = l.split(); g = int(g); end[g] = max(end.get(g, 0), float(e)); n[g] += 1
g = sorted(end); e = np.array([end[x] for x in g])/1725; k = np.array([n[x] for x in g])
print('instructions of wave 0: mean', int(k.mean()), 'min', k.min(), 'max', k.max(), ' end us: percentiles', [round(float(np.percentile(e, p)), 1) for p in (0, 10, 25, 50, 75, 90, 100)])
us = e/k*1000; print('us per 1000 instructions', np.histogram(us, 12))
for i in np.argsort(-e)[:12]: print('group', g[i], 'end', round(e[i], 1), 'instr', k[i], 'us/1000', round(us[i], 2), 'cu if in turn', g[i] % 60)
