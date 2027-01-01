"""pass_.py  whole draft pass, q_b + output_a + output_b in the p8 layout with whole-line kernels, 2 to 6 rows.
 today: MEASURED on card 0 for every row count (cards/dqtoday1.log); cards 1 and 2: MEASURED at six rows (comb2.p1200), other row counts x the measured ratio of card 0.
 new:   DERIVED: simulated with the scalar cache calibrated so that the refuted p8 kernel (q_b, six rows) gives its measured 53.6 us, x measured/simulated of today's kernel.
 LIKELY = new kernels 15 % slower than that: a new kernel of clctx took 1.21 (six rows) and 1.27 (three) times its simulated time.
 Per layer the slowest card counts; x 0.949 = share of these launches on the critical path (6,004 of 40 x 158.2 us).
 State mix: at six rows it shares the q_b launch of card 0 today (55.52 us together); the new launch runs beside a separate mix: 9 us (8 to 10)."""
import json,re
OPS=('q_b','o_a','o_b'); SH={0:dict(q_b=0,o_a=1,o_b=2),1:dict(q_b=6,o_a=5,o_b=4),2:dict(q_b=0,o_a=1,o_b=2)}
SIX={1:dict(q_b=39.68,o_a=36.0,o_b=35.36),2:dict(q_b=54.24,o_a=44.96,o_b=49.12)}; MIXED=55.52; REAL={2:9,3:20,4:12,5:8,6:4}
NOW={(a,int(b)):float(c) for a,b,c in re.findall(r'today only (\S+) rows=(\d) launches=82 median=([\d.]+)',open('../cards/dqtoday1.log',errors='replace').read())}
def sim(m,s):
    k=json.load(open(f'o/f{m}{s}.json'))['kernels']; return [v['us'] for n,v in k.items() if 'q5k_m6_f32@' in n][0],[v['us'] for n,v in k.items() if 'q5k_p8' in n][0]
def ops(m,worse):
    r={}
    for op in OPS:
        old=new=0
        for c in (0,1,2):
            b,w=sim(m,SH[c][op]); now=NOW[op,m]*(SIX[c][op]/NOW[op,6] if c else 1); w*=now/b*worse
            if op=='q_b' and c==0 and m==6: now=MIXED; w+=9
            old=max(old,now); new=max(new,w)
        r[op]=(old,new)
    return r
def gain(m,worse): return sum(a-b for a,b in ops(m,worse).values())*40*.949
if __name__=='__main__':
    for m in REAL:
        for worse,name in ((1,'forecast'),(1.15,'LIKELY  ')):
            print(f'{m} rows {name}: '+' '.join(f'{k} {a:.1f}->{b:.1f}' for k,(a,b) in ops(m,worse).items())+f' us per layer = {gain(m,worse):5.0f} us per pass')
    for worse,name in ((1,'forecast'),(1.15,'LIKELY  '),(1.25,'25 % slower')):
        print(f'real mix of 53 multi-row passes (9/20/12/8/4) {name}: {sum(n*gain(m,worse) for m,n in REAL.items())/53:.0f} us per pass')
