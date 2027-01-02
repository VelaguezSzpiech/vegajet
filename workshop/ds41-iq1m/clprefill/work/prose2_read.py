"""prose2_read.py LOG | test : reading rules of prose2.sh, written on 26 Dec before the run. The rules are those of prose_read.py (bits, words, near ties, plain at BOTH places, faster at each place),
with the places 12,480 and 12,672, and the expert switches must have run too.
FORECAST (DERIVED before the run): steps of the new arm in prose1 (98/54/77/36/14/32 with 1 to 6 rows, 764 words, 9.950 ms per word) minus the expert kernels, MEASURED in the whole
model on top of csarows and p8 (whole1): 0/806/816/998/1,334/1,026 us per pass, 194 ms in all: 9.70 against 10.78 ms per word today, 92.7 -> 103.1 tok/s, +11.2 %. KEPT from half of it on (+5.6 %).
The expert switches are off in one-row passes (whole1: 118 us slower there).
Half of it could come from csarows and dense p8 alone (prose1: +8.4 %). So the run proves the whole version, not the share of the expert kernels: below +8.4 % that share is not shown."""
import re,sys,prose_read as P
P.FC=11.2; P.EXTRA='@none'
SHARE=8.4
def read(t):
    o,b=P.read(t)
    for w in('GU_DEAL','DOWN_TOKS'):
        n=[int(x) for x in re.findall(rf'{w} ran launches=(\d+)',t)]
        if not n or max(n)==0: b.append(f'{w} not active')
    if re.search('SPEC LONG no time',t): b.append('something found no time, see the lines "SPEC LONG no time"')
    pl=set(re.findall(r'MEASURED SPEC \S+ \S+@(\d+) ',t))
    if pl and pl!={'12480','12672'}: b.append(f'places {sorted(pl)}')
    g=[float(x) for l in o for x in re.findall(r'TOGETHER: .*? ([+-][\d.]+) %, forecast',l)]
    if g: o.append(f'expert kernels: {"in the direction of the forecast, over the +8.4 % of prose1" if g[0]>SHARE else "share NOT shown, not over the +8.4 % of prose1"} (another run and another second place, only a hint)')
    return o,b
def test():
    import io,contextlib
    P.FC=5.1; P.EXTRA='@12672'
    with contextlib.redirect_stdout(io.StringIO()): P.test()
    P.FC=11.2; P.EXTRA='@none'
    src=[]; f=P.read; P.read=lambda t,*a:(src.append(t),f(t,*a))[1]
    P.FC=5.1; P.EXTRA='@12672'
    with contextlib.redirect_stdout(io.StringIO()): P.test()
    P.read=f; P.FC=11.2; P.EXTRA='@none'
    on='GU_DEAL ran launches=5 old\nDOWN_TOKS ran launches=9 other\n'
    good=re.sub(r'ms/token=10\.8 tok/s=[\d.]+','ms/token=10.2 tok/s=98.0',src[0].replace('@12864','@12672'))
    assert not read(good+on)[1],read(good+on)
    for bad in(good,good+on+'SPEC LONG no time for arm -1 at p@12672\n',src[0]+on,re.sub('ms/token=10.2 ','ms/token=10.9 ',good)+on,good.replace('SPEC-EQUAL dspark-lazy-prune p@12672','x')+on,(good+on).replace('GU_DEAL ran launches=5','GU_DEAL ran launches=0')): assert read(bad)[1]
    print('PASS reader test')
if __name__=='__main__':
    if sys.argv[1]=='test': test(); sys.exit()
    o,b=read(open(sys.argv[1],errors='replace').read()); print('\n'.join(o)); print('REFUTED OR INCOMPLETE: '+'; '.join(b) if b else 'KEPT: ALL RULES HOLD'); sys.exit(bool(b))
