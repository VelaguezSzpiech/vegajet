# spread.py LOG...   from logs alone: draft step per entry (mean over steps, median, what single steps add), verify pass per row count against the host's time for recording
import re,sys,collections,os
for path in sys.argv[1:]:
    E={}; R=collections.defaultdict(dict); key=None
    for l in open(path,errors='replace'):
        m=re.match(r'MEASURED SPEC entry (\d+) (\S+) case (\w+): \d+ tokens in (\d+) rounds',l)
        if m: key=(int(m[1]),m[3]); E[key]=dict(arm=m[2],rounds=int(m[4]),copy=0)
        m=re.match(r'MEASURED COPY entry +(\d+) .*?: (\d+) of',l)
        if m and key: E[key]['copy']=int(m[2])
        m=re.search(r'draft step on the cards ([\d.]+) \+ host before the draft ([\d.]+) \+ verify pass ([\d.]+)',l)
        if m and key: E[key].update(d=float(m[1]),v=float(m[3]))
        m=re.search(r'parts, median us: draft step on the cards ([\d.]+)',l)
        if m and key: E[key]['med']=float(m[1])
        m=re.match(r'MEASURED ROWS entry (\d+) \S+ case (\w+) rows (\d), NEW.*?: (\d+) passes, median ([\d.]+) us a pass, launches recorded in ([\d.]+) us, waited ([\d.]+)',l)
        if m: R[(int(m[1]),m[2])][int(m[3])]=(int(m[4]),float(m[5]),float(m[6]),float(m[7]))
    for k,e in sorted(E.items()):
        if 'med' not in e or 'dmri' in e['arm']: tail=' (stamped arm)' if 'dmri' in e['arm'] else None
        else: tail=''
        if tail is None: continue
        n=e['rounds']-e['copy']; mean=e['d']*e['rounds']/n
        r=R.get(k,{}); w=sum(x[0] for x in r.values()) or 1
        print('%-22s e%d %-5s form %-7s soon=%d early=%d median %5.0f mean %5.0f, single steps add %6.1f ms | verify %6.0f, by medians %6.0f, recorded %5.0f, waited %4.0f%s'%(os.path.basename(path)[:22],k[0],k[1],(re.search(r'@(spec\w*)',e['arm']) or [0,'-'])[1],'@soon' in e['arm'],'+early' in e['arm'],e['med'],mean,(mean-e['med'])*n/1000,e['v'],*(sum(x[0]*x[i] for x in r.values())/w for i in (1,2,3)),tail))
