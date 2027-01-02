from pathlib import Path
src=Path('ib.py').read_text()
exec(src)
s=s.replace('if(mx>=1e-4){printf("FAIL idx %u %u %g\\n",m,v+100*fused,mx);continue;}','').replace('PASS idx ', 'CEILING idx ').replace('0,1}){\n     auto candidate', '0}){\n     auto candidate')
s=s.replace('if(c)candidate();else orig();','if(c){q.dispatch(ln,la,true,m);}else orig();').replace('v:{30,31,34,35,38,39,42}', 'v:{34}').replace('i<41','i<33').replace('times[0][20],times[1][20]','times[0][16],times[1][16]')
Path('iexp.cpp').write_text(s)
