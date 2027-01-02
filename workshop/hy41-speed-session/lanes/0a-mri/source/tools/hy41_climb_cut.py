# SPDX-License-Identifier: AGPL-3.0-only
"""Generate private planner header: cut each strip near the nearest task boundary."""
from pathlib import Path
import sys
bias=int(sys.argv[1]); assert 0<=bias<=10
p=Path('ops/kernels/vj_hy41_down_rows_abi.hpp')
t=p.read_text(); key='(rest + p.c[i] - 1u) / p.c[i]'
assert t.count(key)==1
# If rounded to the previous class end, t equals that class end. Otherwise
# rest strictly exceeds its cost and unsigned subtraction is valid.
t=t.replace(key,f'(rest + (p.c[i] - 1u) * {bias}u / 10u) / p.c[i]')
out=Path(sys.argv[2])/p; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(t)
