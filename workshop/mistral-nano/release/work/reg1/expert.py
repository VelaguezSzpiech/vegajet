import csv,glob,statistics as st,collections
rows={}
for r in csv.DictReader(open(glob.glob('expert2/*/*counter*')[0])):
 a=rows.setdefault(int(r['Dispatch_Id']),dict(kernel=r['Kernel_Name'][7:],vg=int(r['VGPR_Count']),us=(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e3))
 a[r['Counter_Name']]=int(float(r['Counter_Value']))
for j,m in enumerate([20,30]):
 print('M',m)
 group=collections.defaultdict(list)
 for r in list(rows.values())[j*84+14:(j+1)*84]:group[r['kernel']].append(r)
 for name,xx in group.items():
  print(name,*[round(st.median(x[k] for x in xx),2)for k in 'vg us SQ_WAVES SQ_LDS_BANK_CONFLICT TCC_HIT TCC_MISS SQ_INSTS_VALU'.split()])
