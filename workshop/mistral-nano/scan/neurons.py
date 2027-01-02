import numpy as np
UP,DN=(768,4096),(4096,768)
def zero_elems(raw,shape):          # shape=(row_len, rows); MXFP4 block = scale byte + 16 code bytes
    ne0,ne1=shape
    q=np.frombuffer(raw,np.uint8).reshape(ne1,ne0//32,17)[:,:,1:]
    z=np.concatenate([(q&7)==0,((q>>4)&7)==0],axis=2)
    return z.reshape(ne1,ne0)
def dead(up_raw,dn_raw):            # neuron i: row i of w1 (up), column i of w2 (down)
    u=zero_elems(up_raw,UP).all(axis=1); d=zero_elems(dn_raw,DN).all(axis=0)
    return int(u.sum()),int(d.sum()),int((u|d).sum()),float(zero_elems(dn_raw,DN).mean())
