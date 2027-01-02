import sys,numpy as np
sys.path.insert(0,'/srv/dev-bulk/builds/hy41/decode3/w-en3/tools')
import hy41_golden as g
R='/srv/dev-bulk/builds/hy41/decode3/en3/real/'; f=lambda n:np.fromfile(R+n,'<f4').astype('f8')
def kvprod(l,rn):
    b=np.fromfile(R+f'{l}.kv',np.uint8)
    return b
for file in('core/dump-first6/en.hyg','core/dump-first12/en.hyg'):
  try: G=g.read('/srv/dev-bulk/builds/hy41/'+file)
  except Exception as e: print(file,e); continue
  for p in(0,1,16):
    for l in(1,11,21,31):
        if ('engram_out',l,p) not in G: continue
        A=G['l_out',l-1,p].astype('f8'); E=G['engram_out',l,p].astype('f8'); d=(E-A).reshape(4,3072); esc=f(f'{l}.escale').reshape(4,3072)
        # d_c = s (g_c + scale_c): differences between streams give s without the gates
        print(file[5:16],'pos',p,'layer',l,'|engram part| / |streams| %.3f'%(np.linalg.norm(E-A)/np.linalg.norm(E)))
