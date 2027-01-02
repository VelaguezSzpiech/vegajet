#!/usr/bin/env python3
"""save1m_read.py ONE.log TWO.log THREE.log [--remove F.chat] | test : one chat near 1,048,576 words, saved (ONE), continued and saved again by a new program (TWO), continued by a third one (THREE). Commands: save1m.sh.
Rule, fixed on 26 Dec 2026 before any card run. Bit for bit without tolerance, except `whole`:
 finished  each log has exactly one line `prefill comparison PASS`, and nowhere FAIL, FATAL, GPU FAULT, NOT SAVED or CUT OFF; one save in ONE (behind message 2), one in TWO, none in THREE; the same file and mark in all three,
           one piece when TWO loads it, two when THREE does
 far       ONE begins at word 1,047,552, every message of all three programs is read behind it, six words a step; the last word lies inside the context of 1,048,576
 cards     at every place of the three programs the cards hold what the host holds, row by row
 saved     both saves: what a reader gets from the file right after saving = the state in the program (K/V rows and index keys, windows and remainders, rows of the draft model, words)
 state     TWO after loading = ONE behind message 2; THREE after loading = TWO behind its message
 added     bytes written, to 0.1 MB: ONE all rows (890 bytes a word) and the list, TWO only the rows of its new words and the list
 read      the message of 22 words: distribution of the next word over all words, next word and first draft with its probabilities are the same in TWO as in ONE, where the chat went on without the disk
 drafted   in both answers of ONE and in that of TWO at least one step took words back
 whole     ONE behind message 3, two drafted answers in the context: distribution against the text behind the kept state read at once with normal math: KL at most 0.15 nats, best word at most 0.5 below the best one; the numbers
           are judged here, not the printed PASS. By `read` this is also the distribution of TWO
 memory    card memory: the line `lowest` says PASS in each log, and the text of the check in ONE takes less than 176,128 bytes more on card 0 than the chat before it (e75de995)
Told, not judged, but they must be there: seconds of both saves, and of loading with a cold and a warm page cache (NAME.load of save1m.sh, beside this file).
--remove deletes the file and its .rows only after PASS and only if both carry the mark and the path of these logs.
What it does not show: speed, the quality of text at that length (p1m is a real tail on a built state), a distribution check behind the answers of TWO and THREE."""
import os,re,struct,sys
H='([0-9a-f]{16})'; BASE=1047552; HERE=os.path.dirname(os.path.realpath(__file__))
def listing(words,pieces): return 64+16*pieces+4*words+128*3*5120*4+40*(8+128*528)+sum(2*(8+r*512*4) for r in (2,2,2,1))+8 # bytes of FILE.chat; words = those of the state and the open one
def rows(p): return sum(p//r*356 for r in (2,2,2,1))
def saves(t): return re.findall(rf'^MEASURED CHAT 1 saved behind message (\d+): (\d+) words, ([\d.]+) MB written and read back in ([\d.]+) s, both files [\d.]+ MB, mark {H} in (\S+)$',t,re.M)
def loads(t): return re.findall(rf'^MEASURED CHAT 1 goes on from (\S+): (\d+) words, (\d+) pieces, mark {H}$',t,re.M)
def mark(ts):
    a,b,l,m=saves(ts[0]),saves(ts[1]),loads(ts[1]),loads(ts[2])
    if [len(x) for x in (a,b,l,m,saves(ts[2]),loads(ts[0]))]!=[1,1,1,1,0,0]: return None
    a,b,l,m=a[0],b[0],l[0],m[0]; return (a[5],a[4]) if (a[0],b[0])==('2','1') and a[4]==b[4]==l[3]==m[3] and a[5]==b[5]==l[0]==m[0] and (l[2],m[2])==('1','2') and a[1]==l[1] and b[1]==m[1] else None
def loading(text,path,mk): return re.findall(rf'^MEASURED LOAD (\d+) words, (\d+) pieces, mark {mk} from {re.escape(path)}: ([\d.]+) s from the drive, ([\d.]+) s from memory',text,re.M) if path and 'FAIL' not in text else []
def read(ts,ld=('','')):
    r=[]; add=lambda n,ok,x='':r.append((n,bool(ok),str(x)[:500])); one,two,three=ts
    st=[re.findall(rf'^MEASURED CHAT-STATE (loaded|written) chat 1 at (\d+): rows {H} windows {H} draft rows {H} cards (.*)$',t,re.M) for t in ts]; fl=[re.findall(rf'^MEASURED CHAT-STATE file chat 1 at (\d+): rows {H} windows {H} draft rows {H} words (.*)$',t,re.M) for t in ts]
    rd=[re.findall(rf'^MEASURED CHAT-STATE read chat 1 at (\d+): distribution {H} next (\d+) draft {H}$',t,re.M) for t in ts]; ms=[re.findall(r'^MEASURED CHAT 1 message \d+ \(\w+\): context (\d+) to (\d+), \d+ new words read in [\d.]+ s = [\d.]+ words/s \((.*?), (\d+) tiles',t,re.M) for t in ts]
    shape=[[x[0] for x in s] for s in st]==[['written']*3,['loaded','written'],['loaded','written']] and [len(x) for x in rd]==[len(x) for x in ms]==[3,1,1] and [len(x) for x in fl]==[1,1,0]; m=mark(ts)
    bad=[(i+1,w) for i,t in enumerate(ts) for w in ('FAIL','FATAL','GPU FAULT','NOT SAVED','CUT OFF') if w in t]; add('finished',not bad and m and all(len(re.findall(r'^prefill comparison PASS',t,re.M))==1 for t in ts),bad or m)
    add('far',shape and int(ms[0][0][0])==BASE and all(int(a)>=BASE and int(b)>int(a) and h=='six words a step' and n=='0' for x in ms for a,b,h,n in x) and max(int(s[-1][1]) for s in st)<1048576,ms); add('cards',shape and all(x[5]=='equal' for s in st for x in s))
    add('saved',shape and fl[0][0][:4]==st[0][1][1:5] and fl[1][0][:4]==st[1][1][1:5] and fl[0][0][4]==fl[1][0][4]=='equal',fl); add('state',shape and st[1][0][1:5]==st[0][1][1:5] and st[2][0][1:5]==st[1][1][1:5],[s[0] for s in st[1:] if s])
    a,b=(saves(t) for t in ts[:2]); ok=bool(m and shape)
    if ok: p,q=int(a[0][1]),int(b[0][1]); want=(rows(p)+listing(p+1,1),rows(q)-rows(p)+listing(q+1,2)); ok=p==int(st[0][1][1]) and q==int(st[1][1][1]) and all(abs(float(x[0][2])*1e6-w)<=1e5 for x,w in zip((a,b),want))
    add('added',ok,[(x[1],x[2]+' MB') for x in a+b]); add('read',shape and rd[1][0]==rd[0][2],(rd[0][2:],rd[1]))
    s=[re.findall(r'^MEASURED CHAT-STATE steps chat 1 behind \d+: (\d+) steps, (\d+) of them with words taken back$',t,re.M) for t in ts]; add('drafted',len(s[0])==3 and len(s[1])==1 and all(int(x[1])>0 for x in s[0][:2]+s[1]),s)
    k=re.findall(r'^MEASURED CHAT CHECK state of chat (\d+) after (\d+) messages, (\d+) words, against the whole text read at once with normal math from the kept state at (\d+) on: KL (-?[\d.]+) nats, .*?, gap (-?[\d.]+): (\w+)$',one,re.M)
    add('whole',shape and len(k)==1 and k[0][:2]==('1','3') and k[0][2]==rd[0][2][0] and int(k[0][3])==BASE and float(k[0][4])<=0.15 and float(k[0][5])<=0.5 and k[0][6]=='PASS',k)
    g=lambda w:[int(x) for x in re.findall(rf'^MEASURED SPEC-MEMORY {w} card 0: .* this process alone (-?\d+)$',one,re.M)]; c,d=g(r'chat1-message3'),g(r'chat1-check'); low=[re.findall(r'^MEASURED SPEC-MEMORY lowest: (\d+) bytes left .*, 0 failed, .*: (\w+)$',t,re.M) for t in ts]
    add('memory',len(c)==len(d)==1 and min(c+d)>0 and d[0]-c[0]<176128 and all(len(x)==1 and x[0][1]=='PASS' for x in low),(c,d,low))
    l=[loading(x,*(m or ('','')))[-1:] for x in ld]; fits=shape and m and all(l) and [(x[0][0],x[0][1]) for x in l]==[(st[1][0][1],'1'),(st[2][0][1],'2')]
    add('times',fits,f'first save {a[0][3]} s, added save {b[0][3]} s, loading from the drive {l[0][0][2]} and {l[1][0][2]} s, from memory {l[0][0][3]} and {l[1][0][3]} s' if fits else l); return r
def remove(ts,f):
    m=mark(ts)
    try: ours=bool(m) and m[0]==f and not os.path.islink(f) and not os.path.islink(f+'.rows') and f'{struct.unpack("<Q",open(f,"rb").read(32)[24:])[0]:016x}'==m[1]==f'{struct.unpack("<Q",open(f+".rows","rb").read(16)[8:])[0]:016x}'
    except (OSError,struct.error): ours=False
    if ours: os.unlink(f); os.unlink(f+'.rows')
    print(('removed ' if ours else 'LEFT ALONE, not of these runs: ')+f); return ours
def logs(F='/x/f.chat',mk=77): # words 1,047,552 +300+99 =..951, +32+99 = 8,082, +23+99 = 8,204, +32+99 = 8,335
    h=lambda i:f'{i*0x9e3779b97f4a7c15%2**64:016x}'; z=lambda n,i:f'at {n}: rows {h(i)} windows {h(i+1)} draft rows {h(i+2)}'; s=lambda w,n,i:f'MEASURED CHAT-STATE {w} chat 1 {z(n,i)} cards equal\n'; f=lambda n,i:f'MEASURED CHAT-STATE file chat 1 {z(n,i)} words equal\n'
    m=lambda k,a,b,i,back:f'MEASURED CHAT-STATE read chat 1 at {b}: distribution {h(i)} next {i} draft {h(i+1)}\nMEASURED CHAT 1 message {k} (a2): context {a} to {b}, {b-a} new words read in 3.0 s = 99.0 words/s (six words a step, 0 tiles; waited for Engram rows from disk 0.000 s)\nMEASURED CHAT-STATE steps chat 1 behind {b}: 40 steps, {back} of them with words taken back\n'
    sv=lambda k,n,mb:f'MEASURED CHAT 1 saved behind message {k}: {n} words, {mb/1e6:.1f} MB written and read back in 4.30 s, both files 948.0 MB, mark {mk:016x} in {F}\n'; go=lambda n,p:f'MEASURED CHAT 1 goes on from {F}: {n} words, {p} pieces, mark {mk:016x}\n'; mem=lambda w,n:f'MEASURED SPEC-MEMORY {w} card 0: used 33448738816 of 34342961152 bytes, beside it 1, this process alone {33427628032+n}\n'
    end='MEASURED SPEC-MEMORY lowest: 374681600 bytes left under 31.5 GiB, card 0 at x, 12 readings, 0 failed, limit 67108864: PASS\nprefill comparison PASS \n'; A,B,C,E=1047951,1048082,1048204,1048335
    one=m(1,BASE,BASE+300,1,9)+s('written',A,10)+m(2,A,A+32,3,8)+s('written',B,20)+sv(2,B,rows(B)+listing(B+1,1))+f(B,20)+m(3,B,B+23,5,7)+s('written',C,30)+mem('chat1-message3',0)+f'MEASURED CHAT CHECK state of chat 1 after 3 messages, {B+23} words, against the whole text read at once with normal math from the kept state at {BASE} on: KL 0.00082 nats, same next word, gap 0.000: PASS\n'+mem('chat1-check',4096)+end
    two=go(B,1)+s('loaded',B,20)+m(1,B,B+23,5,6)+s('written',C,40)+sv(1,C,rows(C)-rows(B)+listing(C+1,2))+f(C,40)+end; three=go(C,2)+s('loaded',C,40)+m(1,C,C+32,7,0)+s('written',E,50)+end
    ld=[f'CACHE before: 0.0 and 0.0 MB\nMEASURED LOAD {n} words, {p} pieces, mark {mk:016x} from {F}: 2.33 s from the drive, 0.35 s from memory, both\n' for n,p in ((B,1),(C,2))]; return [one,two,three],ld,h
def test():
    import tempfile
    ts,ld,h=logs(); ok=lambda t,l=ld:{x[0]:x[1] for x in read(t,l)}; assert all(ok(ts).values()),read(ts,ld); n=0; P='prefill comparison PASS'
    T=[(0,'finished',P,''),(1,'finished',P,P+'\n'+P),(2,'finished',P,'GPU FAULT\n'+P),(2,'finished',P,'prefill comparison FAIL'),(1,'finished',f'{77:016x}',f'{78:016x}'),(1,'finished','/x/f.chat','/x/g.chat'),(2,'finished','2 pieces','1 pieces'),(0,'finished','behind message 2:','behind message 1:'),(1,'finished','MEASURED CHAT 1 saved','CHAT 1 NOT SAVED'),(2,'finished','goes on','x'),(0,'finished',P,'answer, CUT OFF\n'+P),
       (0,'far','context 1047552','context 12288'),(1,'far','six words a step, 0','normal math, 1'),(2,'far','1048335','1048576'),(0,'cards','cards equal','cards DIFFER'),(1,'cards','cards equal','cards NOT READ'),(2,'cards','cards equal','cards DIFFER'),(0,'saved','words equal','words DIFFER'),(1,'saved','words equal','words DIFFER'),
       (0,'read',h(5),h(99)),(1,'read',h(5),h(99)),(1,'read','next 5','next 6'),(1,'read',h(6),h(99)),(0,'drafted','9 of them','0 of them'),(0,'drafted','8 of them','0 of them'),(1,'drafted','6 of them','0 of them'),
       (0,'whole','KL 0.00082','KL 0.15001'),(0,'whole','gap 0.000','gap 0.501'),(0,'whole','after 3','after 2'),(0,'whole',' from the kept state at 1047552 on',''),(0,'whole','MEASURED CHAT CHECK','x'),(0,'whole','0.000: PASS','0.000: OPEN'),(0,'memory',str(33427628032+4096),str(33427628032+176128)),(0,'memory','chat1-check card','x'),(1,'memory','67108864: PASS','67108864: LOW'),(2,'memory','SPEC-MEMORY lowest','x'),(2,'memory',' 0 failed',' 1 failed')]
    T+=[(1,'state',h(i),h(99)) for i in (20,21,22)]+[(2,'state',h(i),h(99)) for i in (40,41,42)]; mb=lambda t:saves(t)[0][2]+' MB'
    T+=[(0,'added',mb(ts[0]),'900.0 MB'),(1,'added',mb(ts[1]),mb(ts[0])),(1,'added',mb(ts[1]),f'{float(saves(ts[1])[0][2])+.3:.1f} MB')]
    for i,rule,a,b in T: x=list(ts); assert a in x[i],a; x[i]=x[i].replace(a,b,1); assert not ok(x)[rule],(rule,a,b); n+=1
    for i,js in ((0,(20,21,22)),(1,(40,41,42))): # only the line of the file
        for j in js: L=ts[i].split('\n'); k=[q for q,l in enumerate(L) if ' file chat ' in l]; L[k[0]]=L[k[0]].replace(h(j),h(99)); x=list(ts); x[i]='\n'.join(L); assert not ok(x)['saved']; n+=1
    for i in (0,1):
        for a,b in ((f'{77:016x}',f'{78:016x}'),('MEASURED LOAD','x'),('CACHE before','FAIL not cold\nCACHE before'),('MEASURED LOAD 1048','MEASURED LOAD 1047')): x=list(ld); assert a in x[i]; x[i]=x[i].replace(a,b,1); assert not ok(ts,x)['times'],(a,b); n+=1
    assert not any(ok(['','',''],['','']).values()) and not ok([ts[0],ts[2],ts[1]])['finished']; n+=1
    with tempfile.TemporaryDirectory() as d:
        F=d+'/f.chat'; t,_,_=logs(F); put=lambda k,r:(open(F,'wb').write(struct.pack('<8Q',1,0,0,k,0,0,0,0)),open(F+'.rows','wb').write(struct.pack('<2Q',1,r)))
        for k,r in ((78,77),(77,78)): put(k,r); assert not remove(t,F) and len(os.listdir(d))==2; n+=1
        put(77,77); assert not remove(ts,F) and not remove(t,d+'/g.chat') and len(os.listdir(d))==2; assert remove(t,F) and not os.listdir(d); n+=2
    print(f'PASS save1m_read: {n} planted faults refused')
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['test']: test(); sys.exit()
    if len(a) not in (3,5) or (len(a)==5 and a[3]!='--remove'): sys.exit(__doc__)
    ts=[open(f,errors='replace').read() for f in a[:3]]; ld=[]
    for f in a[1:3]: p=os.path.join(HERE,os.path.basename(f)[:-4]+'.load'); ld.append(open(p).read() if os.path.exists(p) else '')
    r=read(ts,ld)
    for n,ok,x in r: print('PASS' if ok else 'FAIL',n,x)
    ok=all(x[1] for x in r); print('RESULT','PASS: a chat of a million words goes on from its file' if ok else 'FAIL: the files stay, report it')
    if ok and len(a)==5: remove(ts,a[4])
    sys.exit(not ok)
