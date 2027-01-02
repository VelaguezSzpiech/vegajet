import subprocess,re,json
def best(now,n,b,fmt='Q8_0',rows=1):
    w={"launches":1,"bytes":int(b),"weights":int(b),"format":fmt,"rows":rows}
    if b==0: w={"launches":1,"bytes":200000,"weights":0,"rows":rows}
    o=subprocess.run(['python3','-B','judge.py','placement',str(now),str(n),json.dumps(w)],capture_output=True,text=True,cwd='/srv/dev/projects/irongate',timeout=60).stdout
    m=re.search(r'best possible ([\d.]+)',o); return float(m[1]) if m else None
# block: launches, us per step short (trace at 8 scaled = 1090 value minus known growth), floor us, format, dense
B=[('gate/up (GuS64)',41,843,490,'IQ3_XXS',0),('expert down',41,648,286,'IQ3_XXS',0),('attend+gate',30,740,640,'Q8_0',1),('attend+gate+index',12,180,120,'Q8_0',1),
('out',42,917,768,'Q8_0',1),('q_a+kv_a',42,464,261,'Q8_0',1),('q_b',42,366,256,'Q8_0',1),('k_b',42,215,96,'Q8_0',1),('values',42,240,128,'Q8_0',1),
('ffn_first',41,524,289,'Q8_0',1),('ffn_out',41,492,318,'Q8_0',1),('ffn_in',41,293,0,'',0),('sites',80,1079,36,'',0),('engram, 4 layers',12,321,118,'Q8_0',1),('head, rest',11,240,197,'Q8_0',0)]
R=862e3
tot=[0]*5; print(f"{'block':20}{'now':>7}{'floor':>7}{'best':>7}  gap to best")
for n,c,u,f,fmt,d in B:
    b=f/c*R*1.0; x=best(u/c,c,b,fmt or 'Q8_0'); x=min(x if x else u/c,u/c); 
    y=best(u/c,c,b*0.647,'Q5_K') if d else None; z=best(u/c,c,b*0.53,'Q4_K') if d else None
    y=min(y,x) if y else x; z=min(z,x) if z else x
    tot[0]+=u;tot[1]+=f;tot[2]+=x*c;tot[3]+=y*c;tot[4]+=z*c
    print(f"{n:20}{u:7.0f}{f:7.0f}{x*c:7.0f}{u-x*c:7.0f}   Q5 {y*c:6.0f}  Q4 {z*c:6.0f}")
print('sum now %.0f floor %.0f best %.0f bestQ5 %.0f bestQ4 %.0f'%tuple(tot)); print('tok/s',[round(1e6/t) for t in tot])
print('\nMTP: tokens per round = 1 + accepted of 3: en 2.58 code 2.95 tool 2.87')
for name,v,d in [('today: 4 rows 14943-620, draft 2264',14323,2264),('4 rows 12000, draft 2264',12000,2264),('4 rows 9600, draft 1550',9600,1550),('4 rows 8500, draft 1550',8500,1550)]:
    print(f'{name:40}',[round(t/(v+d)*1e6) for t in (2.58,2.95,2.87)])
for t,n in ((2.58,'en'),(2.95,'code'),(2.87,'tool')): print(n,'verify step for 250 tok/s with 1550 us draft: %.0f us'%(t/250*1e6-1550))
print('\nFloor of 4 rows: dense read once, experts 2.65 x:',4029+1.65*776,'arithmetic 4 rows:',4*686)
