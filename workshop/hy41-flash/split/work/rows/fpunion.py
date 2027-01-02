#!/usr/bin/env python3
# fpunion.py JOINED:KERNEL REF:KERNEL REF:KERNEL   as tools/hy41_fp_check.py, for a kernel joined from two: kinds of rounding instructions against both references together, the mode against each
import sys
src = open('/srv/dev/projects/hy41-flash/split/src/tools/hy41_fp_check.py').read().split("new, ref = ")[0]; ns = {}; exec(src, ns)
j, *rs = (x.rsplit(':', 1) for x in sys.argv[1:]); a = set(ns['kinds'](*j)); b = [set(ns['kinds'](*r)) for r in rs]; extra = sorted(a-set.union(*b)); same = all(ns['mode'](*j) == ns['mode'](*r) for r in rs)
ok = a and all(b) and not extra and same; print('union', 'PASS' if ok else f'FAIL {extra} mode {same}'); sys.exit(not ok)
