# simulator only: IN.hsaco OUT.hsaco KERNEL, declare 40 vector registers (what if it fitted). Never for a card.
import struct,sys,subprocess
i,o,k=sys.argv[1:]; b=bytearray(open(i,'rb').read()); out=subprocess.run(['/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf','-sS',i],capture_output=True,text=True).stdout
va=int([l.split() for l in out.splitlines() if k+'.kd' in l][0][1],16); sec=[l for l in out.splitlines() if '.rodata' in l][0].replace('[ ','[').split()
p=va-int(sec[3],16)+int(sec[4],16)+48; r1,=struct.unpack_from('<I',b,p); print('declared',((r1&63)+1)*4); struct.pack_into('<I',b,p,(r1&~63)|9); open(o,'wb').write(b)
