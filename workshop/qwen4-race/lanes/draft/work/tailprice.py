from roundsim import records,np
from collections import defaultdict
x=defaultdict(lambda: np.zeros(2)); y=defaultdict(lambda: np.zeros(2))
for t in records('trace_launches'):
    if t['context']=='118K' and t['layer']=='40' and t['kernel']=='vj_q4_mtp_add_streams' and t['card']=='0':
        x[t['chats']]+=float(t['launches'])*np.array([1,float(t['groups'])/32])
for t in records('trace_layers'):
    if t['context']=='118K' and t['layer']=='40':
        pre=t['part'] in ('draft in','mix in, attention','full in','full store')
        y[t['chats']][0 if pre else 1]+=float(t['critical_path_us'])
coefs=np.linalg.lstsq([x[c] for c in x],[y[c] for c in x],rcond=None)[0]
print('DERIVED us launch, us/row: pre, post cache',coefs)
for chats in (16,30):
    for p in (0,.25,.5,.65,.8):
        k=chats*p
        base=np.array([1,chats+k])@coefs
        print('DERIVED chats',chats,'held/chat',p,'old/trimmed/saved us',round(sum(base)),round(sum(base)-k*coefs[1,1]),round(k*coefs[1,1]))
