import sys,struct,subprocess,msgpack
d=open(sys.argv[1],'rb').read()
shoff=struct.unpack_from('<Q',d,0x28)[0]; es,n=struct.unpack_from('<HH',d,0x3a)
secs=[struct.unpack_from('<IIQQQQIIQQ',d,shoff+i*es) for i in range(n)]
sizes={}
for s in secs:
    if s[1] in (2,11):
        strs=secs[s[6]]
        for off in range(s[4],s[4]+s[5],24):
            nm,info,_,_,val,sz=struct.unpack_from('<IBBHQQ',d,off)
            if info&0xf==2:
                e=d.index(b'\0',strs[4]+nm); sizes[d[strs[4]+nm:e].decode()]=sz
for s in secs:
    if s[1]==7:
        p=s[4]
        while p<s[4]+s[5]:
            ns,ds,t=struct.unpack_from('<III',d,p); p+=12+((ns+3)&~3)
            if t==32:
                for k in msgpack.unpackb(d[p:p+ds],raw=False)['amdhsa.kernels']:
                    nm=k['.name']
                    print(f"{nm:28s} vgpr {k['.vgpr_count']:3d} sgpr {k['.sgpr_count']:3d} scratch {k['.private_segment_fixed_size']} lds {k['.group_segment_fixed_size']} kernarg {k['.kernarg_segment_size']} text {sizes.get(nm)} spill s{k.get('.sgpr_spill_count',0)} v{k.get('.vgpr_spill_count',0)}")
            p+=(ds+3)&~3
