# SPDX-License-Identifier: AGPL-3.0-only
import json,os,sys
from pathlib import Path
D=Path(os.environ['HY_BUILDS'])/'astra3'
def down(v):
    order=os.environ.get('ROW_ORDER','0123')
    if order!='0123': v+='-'+order
    t=json.loads((D/v/'us.json').read_text())
    return sum(n*sum(a*b for a,b in zip(t[f],(16,14,31))) for f,n in [('23',23),('21',11),('18',7)])/75
# Mean code round including draft, host and unchanged one-row passes, krow1b entry 3.
print('%.3f'%(12294+down(sys.argv[1])-down('base')))
