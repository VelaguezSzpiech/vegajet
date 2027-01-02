import csv,glob,statistics as st,sys
rows={}
for r in csv.DictReader(open(glob.glob(sys.argv[1]+'/*/*counter*')[0])):
 if r['Kernel_Name']!='direct':continue
 a=rows.setdefault(int(r['Dispatch_Id']),[int(r['VGPR_Count']),(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1000,{}]);a[2][r['Counter_Name']]=int(float(r['Counter_Value']))
p=list(rows.values())
for i in range(0,len(p),4):
 v=p[i:i+4]
 print(['GDP','UP','VOC'][i//20],[8,10,16,20,30][i//4%5],v[0][0],round(st.median(a[1] for a in v),2),*[st.median(a[2][k]for a in v)for k in ('SQ_WAVES','TCC_MISS','SQ_LDS_BANK_CONFLICT')])
