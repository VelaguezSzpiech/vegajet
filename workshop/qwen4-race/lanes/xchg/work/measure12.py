# Small-row overhead model, not an end-to-end forecast. No exchange exposed to simulator.
import csv,re,statistics
rows=list(csv.DictReader(open('../../swarm/mri/trace_layers.csv')))
logs=open('work/match11.log').read()
extract=lambda k:[float(x) for x in re.findall('^vj_q4_ar_'+k+r'\s+\d+\s+\d+\s+([0-9.]+)',logs,re.M)][::-1]
# table2 30 rows residual, after subtracting one wire pass + local ready-time
residual=2620./80-30*4160/6500-10.17
for m,old,new in zip([1,4,8],extract('hc_ahead'),extract('stripe')):
 step=[float(p['critical_path_us']) for p in rows if p['context']=='118K' and p['chats']==str(m) and p['drafts']=='0' and p['part'].startswith('exchange')];assert len(step)==80
 wire=m*4160/6500; est=80*(new+wire+residual)
 print('rows',m,'local-only us',old,new,'old measured exchange us/step',round(sum(step),1),'derived stripe us/step',round(est,1),'delta us',round(est-sum(step),1))
