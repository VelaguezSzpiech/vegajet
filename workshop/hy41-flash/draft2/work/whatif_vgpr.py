"""whatif_vgpr.py IN OUT KERNEL N   SIMULATOR ONLY: claims N vector registers in the kernel descriptor. The result must never be loaded on a card."""
import sys,struct,subprocess
a,b,k,n=sys.argv[1:]; d=bytearray(open(a,'rb').read()); T='/opt/rocm-6.4.1/llvm/bin/llvm-readelf'
s=[l.split() for l in subprocess.run([T,'-sW',a],capture_output=True,text=True).stdout.splitlines() if l.strip().endswith(k+'.kd')][0]; va=int(s[1],16)
sec=[l.replace('[ ','[').split() for l in subprocess.run([T,'-SW',a],capture_output=True,text=True).stdout.splitlines() if '.rodata' in l][0]; off=va-int(sec[3],16)+int(sec[4],16)+48
r=struct.unpack_from('<I',d,off)[0]; print(k,'claims',((r&63)+1)*4,'->',n); struct.pack_into('<I',d,off,(r&~63)|(int(n)//4-1)); open(b,'wb').write(d)
