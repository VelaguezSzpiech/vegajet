"""tile_forecast.py [WORDS] : time of a long prompt through the tiles, float (fa:0), from tile20a (MEASURED) and the simulator (upper side). Prints the numbers of proofs/iq-tile-long."""
import re,sys,statistics as st
P='/srv/dev/projects/ds41-iq1m/'; N=int(sys.argv[1]) if len(sys.argv)>1 else 65536; t=open(P+'main/work/cards/tile20a.log',errors='replace').read()
T=[(int(p),float(ms)) for p,ms in re.findall(r'tile fa-0 to (\d+): (\d+) ms',t)]; assert len(T)==14
x=[p-640 for p,_ in T]; y=[m for _,m in T]; mx,my=st.mean(x),st.mean(y); slope=sum((a-mx)*(b-my) for a,b in zip(x,y))/sum((a-mx)**2 for a in x)
def tiles(done):
    left=N-done
    if left<=1280: return left
    return 1280 if left-1280>=384 else (left-384)&~15
def low(p,n): return (my+slope*(p+n/2-mx))*n/1280                      # line through the 14 tiles
def high(p,n): return low(p,n)+3*(n/3)*(128.6+49.3)*((p+n/2)/2/16384)/1e3 # plus ALL of the simulated scan and choice of layers 2, 8, 14 (128.6 + 49.3 us per row at 16,384 keys): tile20a shows less
last=(128*(1417+4*773)+128*5*233)/1e3*N/65536                           # last tile: choice of layers 20 to 36 for 128 rows of a card, one launch per row, SIMULATED at 65,536 keys
first_part=[1450*384/1200*0.25,1450*384/1200]                             # layers 20 to 39 for 384 rows: a quarter to all of the time of layers 0 to 19 for the same words, ESTIMATE
p=0; a=b=0; k=0; show=[]
while p<N:
    n=tiles(p); lo,hi=low(p,n),high(p,n)
    if p+n==N: lo+=last*0.4+first_part[0]; hi+=last+first_part[1]
    a+=lo; b+=hi; k+=1; p+=n
    if k in (1,14,26,39) or p+1280>N: show.append((p,n,round(lo),round(hi)))
print(f'{N} words, {k} tiles; slope {slope*1000:.2f} ms per 1,000 words, mean {my:.0f} ms'); [print('  to %d (%d words): %d to %d ms'%s) for s in show]
print(f'tiles {a/1e3:.0f} to {b/1e3:.0f} s = {N/b*1e3:.0f} to {N/a*1e3:.0f} words/s'); print(f'Engram rows from disk, 0.85 to 0.89 ms per word: {N*.85e-3:.0f} to {N*.89e-3:.0f} s; rests at 1.3 to 4 s per tile, rows included: {k*1.3:.0f} to {k*4:.0f} s')
print(f'all {(a/1e3+k*1.3):.0f} to {(b/1e3+k*4):.0f} s; 64-row path (32.3 ms per word active, long20e, 16,512 to 20,480): {N*32.3e-3:.0f} s without rests')
