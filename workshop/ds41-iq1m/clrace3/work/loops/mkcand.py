"""mkcand.py : candidates for the novel side of the 1M scoreboard, all behind the ONE state pn1m (1,047,552 words, tail = 12,288 words of Pride and Prejudice). Written on 26 Dec after pnq looped and before any run of these; no word and no speed of them was seen.
Seen before: the words of pnq and pn1m@1047936. pnq asked for "this part of the story" without the user sign and was answered with phrases of the repeated man page; therefore both questions here name people of the novel and carry the user sign.
c1 c2 c3 : behind the mark a chapter break, then the opening of the first, second, third chapter that begins behind the mark in the same book; writing begins 192 words behind the mark.
u1 u2    : behind the mark the story goes on to the end of a sentence, then <User> question <Assistant></think>. The user sign cannot stand before the text as in a real chat: the state is fixed.
pn1m@1048064 needs no file: the story itself, 512 words behind the mark (the last place the program allows)."""
import re,struct
from pathlib import Path
from tokenizers import Tokenizer
P=Path('/srv/dev/projects/ds41-iq1m'); F=Path('/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far'); O=Path('/srv/dev-bulk/builds/ds41-iq1m-clrace3/wordtexts'); MARK=1047552
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); enc=lambda s:T.encode(s,add_special_tokens=False).ids; rd=lambda p:list(struct.unpack('<%di'%(p.stat().st_size//4),p.read_bytes()))
a=rd(F/'pn1m.ids'); head=a[:MARK]; on=a[MARK:]
s=Path('/srv/dev-bulk/datasets/ds41-iq1m-clctx/pg/1342.txt').read_bytes().decode('utf-8').replace('\r\n','\n'); b,z=re.search(r'\*\*\* START OF.*?\*\*\*',s),re.search(r'\*\*\* END OF',s); s=s[b.end():z.start()]   # cleaned as in mknovel.py
s=re.sub(r'\[Illustration.*?\]\s*','',s,flags=re.S); s=re.sub(r'(?<!\n)\n(?!\n)',' ',s); s=re.sub(r'\n{3,}','\n\n',s); s=re.sub(r' {2,}',' ',s)
here=s.index('What think you of _this_ sentence'); ch=[m.start() for m in re.finditer(r'(?m)^ ?CHAPTER [IVXLC]+\.',s) if m.start()>here][:3]; assert len(ch)==3
def put(name,v):
    assert len(v)%2==0 and 128<=len(v)<=512 and all(0<=x<129280 for x in v); (O/(name+'.ids')).write_bytes(struct.pack('<%di'%(MARK+len(v)),*head,*v)); print(f'{name}@{MARK+len(v)}',repr(T.decode(v[:14],skip_special_tokens=False)),'...',repr(T.decode(v[-70:],skip_special_tokens=False)))
for i,c in enumerate(ch): put(f'c{i+1}',enc('\n\n'+s[c:c+3000])[:192])
Q=("What does Caroline Bingley's letter to Jane say, and what do Jane and Elizabeth each believe it means? Answer in prose, in about 300 words.",
   "Describe Mr. Collins as he appears in the chapters above: what does he want, how does he behave, and how do Elizabeth and Mrs. Bennet react to him? Answer in prose, in about 300 words.")
for i,q in enumerate(Q):
    q=enc('<｜User｜>'+q+'<｜Assistant｜></think>'); assert q[0]==128803
    ends=[n for n in range(1,320) if re.search(r'[.?!][”’]*$',T.decode(on[:n])) and re.match(r'\s',T.decode(on[n:n+3])) and (n+len(q))%2==0 and n+len(q)>=128]; put(f'u{i+1}',on[:ends[0]]+q)
# The pair to pnq@1047744 and pn1m@1047936 WITHOUT the repeated page: only the 12,288 words of the novel (state nv12k), then exactly the same words behind it. Answers the question whether the page makes the loops.
n=rd(P/'clprefill/work/novel/nv12k_on.ids'); pq=rd(O/'pnq.ids'); assert head[-12288:]==n[:12288] and on[:384]==n[12288:12672]
for name,v in (('nvq',n[:12288]+pq[MARK:]),('nvc',n[:12672])): (O/(name+'.ids')).write_bytes(struct.pack('<%di'%len(v),*v)); print(f'{name}@{len(v)}')
