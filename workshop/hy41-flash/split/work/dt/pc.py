import pickle,subprocess,numpy as np
for f in (23,21,18):
    d=pickle.load(open(f'/srv/dev-bulk/builds/hy41/split9/dt/fix{f}.pkl','rb')); p=subprocess.run(['/srv/dev-bulk/builds/hy41/split9/engrt/packcheck',str(f)],input=d['raw'].tobytes(),capture_output=True)
    o=np.frombuffer(p.stdout,'u1'); t=np.asarray(d['tiles']).view('u1').ravel(); print(f,'rc',p.returncode,'bytes',o.size,t.size,'differ',int((o!=t).sum()) if o.size==t.size else 'size')
