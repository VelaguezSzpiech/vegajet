import struct,sys,re
f=sys.argv[1]; b=open(f,'rb').read(32); print('head',struct.unpack('<8i',b))
