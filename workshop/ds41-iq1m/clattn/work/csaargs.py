import struct,collections
A=collections.OrderedDict();cur=None
for l in open('../../clmega/work/traces/mega12-trace-p1200.tsv'):
    t=l.rstrip('\n').split('\t')
    if t[0]=='M': cur=(int(t[1]),int(t[2]))
    elif t[0]=='P' and 'csa_m1' in t[4] and cur==(0,1):
        b=bytes.fromhex(t[17]); q=struct.unpack('<12Q',b[:96]); u=struct.unpack('<14I',b[96:152]); f=struct.unpack('<f',b[152:156])[0]
        print(t[2],t[5:8],'heads',u[8],'N',u[9],'cv',u[:2],'pos',u[6],'flags',u[13] if 0 else struct.unpack('<I',b[156:160])[0],'us',(int(t[11])-int(t[10]))/25, 'sel',hex(q[4]),'cmp',hex(q[3]),'win',hex(q[1]))
