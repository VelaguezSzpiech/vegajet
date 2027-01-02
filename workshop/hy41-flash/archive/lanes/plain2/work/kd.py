import subprocess,struct,glob,os,sys
# kernel descriptors: which user registers does each kernel want
for f in sorted(glob.glob(sys.argv[1]+'/*.hsaco')):
    s=subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-readelf','-sW',f],capture_output=True,text=True).stdout
    sec=subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-readelf','-SW',f],capture_output=True,text=True).stdout
    rows=[l.replace('[ ','[').split() for l in sec.splitlines() if '.rodata' in l]
    b=open(f,'rb').read(); a,o=int(rows[0][3],16),int(rows[0][4],16)
    for l in s.splitlines():
        p=l.split()
        if len(p)==8 and p[7].endswith('.kd') and p[3]=='OBJECT':
            v=int(p[1],16); d=b[o+v-a:o+v-a+64]
            g,pr,ka=struct.unpack_from('<III',d,0); ent=struct.unpack_from('<q',d,16)[0]; r3,r1,r2=struct.unpack_from('<III',d,44); pc=struct.unpack_from('<H',d,56)[0]
            print(f'{p[7][:-3]:34s} lds {g:6d} priv {pr} ka {ka} rsrc1 {r1:#010x} rsrc2 {r2:#010x} rsrc3 {r3:#x} props {pc:#06x} userSGPR {(r2>>1)&31}')
