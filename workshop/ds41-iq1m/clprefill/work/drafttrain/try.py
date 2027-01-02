# try.py CAP DIR: an older recording (.cap) in the new form (.drec), for a dry run of fit.py. Chances from the recorded final rows times the output matrix.
import sys,struct,json,numpy as np,torch; from pathlib import Path
sys.path.insert(0,'/srv/dev/projects/ds41-iq1m/iq1s/src/tools'); from ram_t1_weights import Weights
torch.set_num_threads(6); f,o=Path(sys.argv[1]),Path(sys.argv[2]); W=Weights('$MNT/ai-active/models/deepseek/v4.1-flash-1214-gsq-rco-iq1s','/srv/dev/projects/ds41-iq1m/iq1s/work/cpu/decode.so'); b=f.read_bytes(); n,p=struct.unpack('<2I',b[:8])
ids=np.frombuffer(b,'<i4',n,8); at=8+8*n+n*3*512*4; h=torch.from_numpy(np.frombuffer(b,'<f4',n*5120,at).copy()).view(n,5120); taps=np.frombuffer(b,'<f4',n*15360,len(b)-n*61440).reshape(n,15360)
l=torch.cat([<email>('output.weight',i,min(8192,129280-i)).T for i in range(0,129280,8192)],1); al=l.logsumexp(1); v,k=l.topk(64,1); w=n-p; print('own best word = recorded next word: %d of %d'%((k[p-1:n-1,0].numpy()==ids[p:]).sum(),n-p))
first=max(0,p-128); rows=taps[first:n-1]; z=np.zeros(w-1,np.dtype([('all','<f4'),('id','<u4',64),('v','<f4',64)])); z['all'],z['id'],z['v']=al[p:n-1].numpy(),k[p:n-1].numpy(),v[p:n-1].numpy(); half=(rows/8).astype('<f2'); assert np.isfinite(half).all()
z['id'][:,0]=ids[p+1:]; (o/(f.stem+'.drec')).write_bytes(b'VJDREC1\0'+struct.pack('<8I',p,w,first,len(rows),0,64,8,0)+ids.astype('<i4').tobytes()+half.tobytes()+z.tobytes()); print('16-bit loss relL2 %.2e'%(np.linalg.norm(half.astype('f4')*8-rows)/np.linalg.norm(rows)))
