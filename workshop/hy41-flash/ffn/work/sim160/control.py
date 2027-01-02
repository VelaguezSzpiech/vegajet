"""control.py   the test the other way round: kv_a (Q8) with its rows 4096 bytes apart instead of 3264. If the address rule is the cause, this must become SLOWER on the card."""
import iso
V=dict(model={},l1l2=dict(l1_plain=1,l2_shift=2,l2_hash=0))
for st in (3264,4096):
    for K in (12,24): print('kv_a %d pieces, rows %d bytes apart'%(K,st),' '.join('%s %.0f'%(k,x['us']) for k,x in zip(V,iso.sim(*iso.args(1,K,st),V))),flush=True)
