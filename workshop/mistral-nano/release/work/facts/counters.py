import csv,glob,statistics,collections
rows={}
for r in csv.DictReader(open(glob.glob('pmc/*/*counter*')[0])):
 a=rows.setdefault(int(r['Dispatch_Id']),dict(m=int(r['Kernel_Name'][-1]),vg=int(r['VGPR_Count']),lds=int(r['LDS_Block_Size']),us=(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e3))
 a[r['Counter_Name']]=int(float(r['Counter_Value']))
i=1
for shape,bytes_ in [('GDP',6912*3072*34/32+512*3072*2+32*3072*34/32),('FFN',1376*3072*34/32),('Vocab',87392*3072*34/32)]:
 for m,tiles in [(8,[8]),(10,[8,2]),(20,[8,8,4])][:3 if shape=='GDP' else 2]:
  sets=[]
  for rep in range(6):
   a=[rows[z]for z in range(i,i+len(tiles))];i+=len(tiles)
   assert [z['m']for z in a]==tiles
   if rep:sets.append({k:sum(z[k] for z in a) for k in a[0]})
  r={k:statistics.median(s[k]for s in sets) for k in sets[0]}
  print(shape,m,'+'.join(str(z['vg'])for z in a),round(r['us'],3),*(r[k]for k in 'SQ_WAVES TCC_HIT TCC_MISS SQ_INSTS_VALU SQ_LDS_BANK_CONFLICT'.split()), round(bytes_*len(tiles)/r['us']/1000,1),round(bytes_/r['us']/1000,1),'LDS',*[z['lds']for z in a])
assert i==len(rows)+1
