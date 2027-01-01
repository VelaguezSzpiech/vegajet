print('''pairs 1
suite public
load 249984
layers 15
low 256
variant quality canonical 16384 866
reference diff-scalar-d4 4 1 160 0
reference exact-scalar-d4 4 1 160 1
low 450
variant quality fused 16384 866
teacher diff-batch-d4 4 1 160 0
teacher batch-w2-d4 4 2 160 0
teacher batch-w3-d4 4 3 160 0
teacher exact-batch-d4 4 2 160 1
load 8192
layers 15''')
for m in [1,4,8,12]:
 c=1
 seq=[(0,"copy"),(256,"canonical")] if m==1 else [(0,"copy"),(450,"fused")]
 if m==4:seq[1:1]=[(64,"down"),(128,"open"),(2,"route")]
 if m==8:seq[1:1]=[(128,"open"),(2,"route")]
 if m==12:seq=[(0,'copy'),(450,'control')]
 for loop in [0,1]:
  for mask,tag in (seq if loop==0 else seq[::-1]):
   print(f'low {mask}\nvariant fixed{loop} {tag} 16384 866\nverify fixed {c} {m} 36 0')
   if not loop and tag in ['canonical','fused','control']:print(f'tags fixed {c} {m} 12 0')
print('low 450\nvariant public unified 16384 3938')
for c in [1,2,4]:
 for w in ['prose','code','edit']:
  for k in [0,7 if c==1 else 3]:print('decode',w,c,k,256,0)
