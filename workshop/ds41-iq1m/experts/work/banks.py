# Read GGUF directories and small slices, no model copies. Header walk like meta/gguf_dense.py.
import glob,struct,statistics,collections,re,pathlib
root=pathlib.Path('/srv/ai/work/deepseek-v4.1-flash-1214-gsq-rco-iq1m'); assert (root/'VERIFIED').exists()
sz=[1,1,2,2,4,4,4,1,None,None,8,8,8]
def unpack(s):return struct.unpack('<'+s,f.read(struct.calcsize('<'+s)))
def text():return f.read(unpack('Q')[0])
def skip(t):
 if t==8:text()
 elif t==9:
  a,n=unpack('IQ')
  if a==8:
   for _ in range(n):text()
  else:f.seek(sz[a]*n,1)
 else:f.seek(sz[t],1)
table=pathlib.Path('../src/core/ggml_iq_tables.hpp').read_text().split('uint64_t iq1s_grid[2048] = {')[1].split('};')[0]
grid=[int(x,16).to_bytes(8,'little',signed=False) for x in re.findall(r'0x[0-9a-fA-F]+',table)]
assert len(grid)==2048
codes=[[sum(({255:0,0:1,1:2}[row[k+j]])*3**j for j in range(4)) for row in grid] for k in (0,4)]
total=[]; lines=[]; compact=[]
for p in sorted(root.glob('*-of-00005.gguf')):
 with p.open('rb') as f:
  magic,v,nt,nk=unpack('4sIQQ');assert magic==b'GGUF';align=32
  for _ in range(nk):
   name=text();t,=unpack('I')
   if name==b'general.alignment':align,=unpack('I')
   else:skip(t)
  found=[]
  for _ in range(nt):
   name=text();n,=unpack('I');dims=unpack('Q'*n);ty,off=unpack('IQ')
   if ty==19 and re.fullmatch(rb'blk\.(0|10|20|30|37)\.ffn_(gate|up)_exps\.weight',name):
    assert dims==(5120,2304,384);found.append((name,off))
  start=(f.tell()+align-1)//align*align
  for name,off in found:
   raw=[]
   for e in [0,151,319]:
    f.seek(start+off+e*2304*1000);data=f.read(128*1000)
    for i in range(0,len(data),50):
     h=struct.unpack_from('<8H',data,i+34)
     idx=[data[i+2+t]+256*((h[t//4]>>(3*(t%4)))&7) for t in range(32)]
     banks=collections.Counter(w%32 for w in set(x//2 for x in idx));raw.append(max(banks.values()))
     lines.append(len(set(x//8 for x in idx)))
     compact.append(sum(len(set(tab[x]//16 for x in idx)) for tab in codes))
   print(name.decode(),len(raw),round(statistics.mean(raw),3),max(raw));total.extend(raw)
assert total
print('MEASURED blocks',len(total),'DERIVED max distinct dwords/bank mean',round(statistics.mean(total),3),'p99',statistics.quantiles(total,n=100)[98],'formatted distinct lines per 32',round(statistics.mean(lines),3),'two compact loads',round(statistics.mean(compact),3))
