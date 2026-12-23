import os, pathlib, struct, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'ir'))
from capture_io import load_pair
from offline_divergence import Result
p=pathlib.Path(os.environ['TMPDIR']); a=p/'ref.vjcap'; b=p/'ref2.vjcap'; c=p/'inj.vjcap'
# Independent fixture contract: D=512, FF=1024, two layers, 5 steps.
manifest=[]
for step in range(5):
 for index,layer,op,outs in [(0,0,1,[(0,2048),(1,512),(0,64)]),(16,0,1,[(0,2048),(1,512),(0,64)]),(21,0,9,[(1,1024),(0,128)]),(24,1,1,[(0,2048),(1,512),(0,64)]),(40,1,1,[(0,2048),(1,512),(0,64)]),(45,1,9,[(1,1024),(0,128)])]:
  for out,(dtype,n) in enumerate(outs): manifest.append((step,layer,0,index,out,op,dtype,n))
assert len(manifest)==80
assert load_pair(a,b,manifest)==Result('equal')
assert load_pair(a,c,manifest)==Result('different',(4,0,0,21,0),5,3,'data')
# Remove a complete valid record from both independently, preserving valid framing.
def omit(src,dst):
 data=src.read_bytes(); magic,ver,count,payload=struct.unpack_from('<8sIIQ',data); pos=24; records=[]
 for _ in range(count):
  n=struct.unpack_from('<Q',data,pos+32)[0]; flags=struct.unpack_from('<I',data,pos+28)[0]; end=pos+40+n*(2 if flags&1 else 1); records.append(data[pos:end]); pos=end
 removed=records.pop(7); size=struct.unpack_from('<Q',removed,32)[0]; dst.write_bytes(struct.pack('<8sIIQ',magic,ver,count-1,payload-size)+b''.join(records))
x=p/'omit1.vjcap'; y=p/'omit2.vjcap'; omit(a,x); omit(b,y)
assert load_pair(x,y,manifest)==Result('misaligned',detail='manifest')
assert load_pair(a,y,manifest)==Result('misaligned',detail='manifest')
assert load_pair(x,b,manifest)==Result('misaligned',detail='manifest')
print('PASS independent 80-record manifest: equal, exact bit mismatch, left/right/both omissions')

# The final norm is emitted only on steps 3 and 4, not on earlier prefill.
final_manifest = [(step, 2, 0, 48, out, 1, dtype, n)
                  for step in (3, 4)
                  for out, (dtype, n) in enumerate([(0, 2048), (1, 512), (0, 64)])]
fa, fb, fc = (p / name for name in ('final-ref.vjcap', 'final-ref2.vjcap', 'final-inj.vjcap'))
assert load_pair(fa, fb, final_manifest) == Result('equal')
assert load_pair(fa, fc, final_manifest).status == 'different'
# Test simultaneous and unilateral omissions of final-norm records too.
def omit_first(src, dst):
 data = src.read_bytes(); magic, ver, count, payload = struct.unpack_from('<8sIIQ', data)
 n = struct.unpack_from('<Q', data, 24 + 32)[0]
 flags = struct.unpack_from('<I', data, 24 + 28)[0]
 end = 24 + 40 + n * (2 if flags & 1 else 1)
 dst.write_bytes(struct.pack('<8sIIQ', magic, ver, count - 1, payload - n) + data[end:])
fx, fy = p/'final-omit1.vjcap', p/'final-omit2.vjcap'
omit_first(fa, fx); omit_first(fb, fy)
for left, right in ((fx, fy), (fa, fy), (fx, fb)):
 assert load_pair(left, right, final_manifest) == Result('misaligned', detail='manifest')
print('PASS final norm emitted-step manifest and bilateral omissions')
