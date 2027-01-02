# What a 32-row check must cost. Uses paired run-10 MEASURED throughput.
import csv
for x in csv.DictReader(open('work/SCORES10.tsv'),delimiter='\t'):
 if x['prep']!='2':continue
 n=int(x['chats']); baseline={16:68.3,20:58.4,24:53.7}[n]
 ms=1000*float(x['derived_tok_round'])/float(x['avg_tok_s']);mean=float(x['derived_tok_round']);slow=float(x['min_tok_s'])*ms/1000
 print('DERIVED',n, 'ms %.3f mean/min %.3f/%.3f'%(ms,mean,slow))
 for rate in [baseline,70,100]:
  print('  target %.1f need %.2f holds, at 32 rows (100%%) need %.3f ms, now mean/min need %.3f/%.3f ms'%(rate,n*(ms*rate/1000-1),32000/n/rate,1000*mean/rate,1000*slow/rate))
 if n==16:continue
 # Time saved shrinking live from 16 to 12, 10, 9. Slack assuming no change in width or holds.
 for live in (16,14,12,10,9):
  saved=(n-live)*(.07049-.01719)
  print('  live',live,'saving %.3f ms, needs %.3f holds to beat current, %.3f for plain out of %d'%(saved, n*((ms-saved)*float(x['avg_tok_s'])/1000-1),n*((ms-saved)*baseline/1000-1),32-n))
