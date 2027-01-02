"""show.py LOG   new-token times of every arm, exactness, load"""
import re,sys
for s in open(sys.argv[1],errors='replace'):
    m=re.match(r'MEASURED entry (\d+) (\S+) case (\S+), NEW tokens: (\d+) steps, median ([\d.]+) us on the cards, token to token ([\d.]+)',s)
    if m: print(f'{m[1]:>2} {m[3]:5} {m[4]:>4} steps {float(m[5]):7.0f} {float(m[6]):7.0f} us {1e6/float(m[6]):6.1f} tok/s ',re.sub(r'.*gu64|@card@lines|@ahead@two@ram@mix@query@last@trips','',m[2]))
    if s.startswith('EXACT'): print('          ',re.search(r'case \S+',s)[0],re.search(r'\d+ of \d+ best logits differ',s)[0])
    if re.match(r'loaded|FATAL|STOPPED',s): print(s.strip()[:160])
