"""Print where real weights of each format lie in the model files (header read only): FORMAT=path:offset tensor."""
import struct,glob
D='/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/'
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
want={41:('q1_0','ffn_gate_exps'),19:('iq1s','ffn_gate_exps'),17:('iq2xs','ffn_gate_exps'),14:('q5k','attn_output_b'),16:('q5k','attn_output_b'),30:('bf16','ffn_gate_inp')}
seen={}
kinds={}
for f in sorted(glob.glob(D+'*.gguf')):
    h=open(f,'rb')
    def rd(c): return struct.unpack('<'+c,h.read(struct.calcsize('<'+c)))[0]
    def st(): return h.read(rd('Q'))
    def val(t):
        if t==8: st()
        elif t==9:
            a=rd('I');n=rd('Q')
            if a in S: h.seek(S[a]*n,1)
            else:
                for _ in range(n): val(a)
        else: return h.read(S[t])
    al=32;assert h.read(4)==b'GGUF';rd('I');nt=rd('Q');nk=rd('Q')
    for _ in range(nk):
        k=st();t=rd('I');v=val(t)
        if k==b'general.alignment': al=struct.unpack('<I',v)[0]
    T=[]
    for _ in range(nt):
        n=st().decode();d=[rd('Q') for _ in range(rd('I'))];t=rd('I');T.append((n,d,t,rd('Q')))
    base=(h.tell()+al-1)//al*al
    for n,d,t,o in T:
        kinds.setdefault((n.split('.',2)[-1],t),(n,d,f[-20:],base+o))
for k,v in sorted(kinds.items()): 
    if any(x in k[0] for x in('gate_exps','up_exps','output_b','out_b','gate_inp','attn_o','attn_q_b')): print(k,v)
