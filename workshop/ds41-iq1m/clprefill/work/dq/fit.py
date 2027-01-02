"""fit.py  simulator copy 2 against the 15 points of dqlines1 with 2 to 6 rows: one price for partly written lines (PART_FILL) + one constant per launch"""
import json
M={'q_b':(0,[26.57,26.20,29.24,52.54,53.35]),'o_a':(1,[22.95,25.72,28.32,47.01,49.61]),'o_b':(2,[31.68,33.40,33.41,60.10,61.31])}
def g(f,k='p8'):
    try: return [v['us'] for n,v in json.load(open(f))['kernels'].items() if k in n][0]
    except (OSError,IndexError): return None
if __name__=='__main__':
    base={(o,m):g(f'o/y0.{m}{s}.json') for o,(s,_) in M.items() for m in range(2,7)}
    r=[t[m-2]-base[o,m] for o,(s,t) in M.items() for m in (2,3,4)]; add=sum(r)/len(r); print('measured - simulated at 2 to 4 rows:',' '.join(f'{x:.1f}' for x in r),f'mean {add:.1f}')
    for p in (0,5,7,9):
        e=[]; 
        for o,(s,t) in M.items():
            for m in range(2,7):
                b=base[o,m] if m<5 or p==0 else g(f'o/y{p}.{m}{s}.json'); e.append((o,m,b+add,t[m-2]))
        print(f'price {p}: '+' '.join(f'{o}{m} {b:.0f}/{t:.0f}' for o,m,b,t in e if m>=5)+f' | largest error at 5,6 rows {max(abs(b/t-1) for o,m,b,t in e if m>=5)*100:.0f} %, at 2 to 4 rows {max(abs(b/t-1) for o,m,b,t in e if m<5)*100:.0f} %')
    print('new form, card 0, simulated + constant:',{(o,m):round(g(f'o/n7.{m}{s}.json','p8l')+add,1) for o,(s,_) in M.items() for m in (4,5,6)})
