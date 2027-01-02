"""mktexts.py : two files for words.sh. short.txt = the three texts of clprefill/work/score_short.txt word for word, then q-trial. p1q.ids / pnq.ids = p1m / pn1m up to the mark 1,047,552
(the state fits, it only checks the words up to the mark), then the same text for a while, then a question, writing begins at 1,047,744. Questions fixed on 26 Dec before any run; nobody saw a word or a speed of them."""
import struct,sys
from pathlib import Path
from tokenizers import Tokenizer
D=Path(__file__).parent; P=D.parents[2]; F=Path('/srv/dev-bulk/builds/ds41-iq1m-clprefill/longctx/far'); O=Path('/srv/dev-bulk/builds/ds41-iq1m-clrace3/wordtexts'); O.mkdir(exist_ok=True)
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); enc=lambda s:T.encode(s,add_special_tokens=False).ids; MARK,AT=1047552,1047744
turn=lambda q:enc('\n\n'+q+'<｜Assistant｜></think>'); U=enc('<｜User｜>'); assert len(U)==1
story=turn('Summarise this part of the story, and say what each of the characters wants and why. Answer in prose, in about 300 words.'); paper=turn('Explain the main idea of the last paper above to a reader from another field. Answer in prose, in about 300 words.')
src=(P/'clprefill/work/score_short.txt').read_text().splitlines(); out=list(src); t=next(l.split() for l in src if l.startswith('p-trial ')); v=[int(x) for x in t[2:]]; assert len(v)==1200
v=v[:1]+U+v[1:1200-1-len(story)]+story; assert len(v)==1200; out.append(f"q-trial 1200 {' '.join(map(str,v))}"); (D/'short.txt').write_text('\n'.join(out)+'\n')
for name,old,q in (('p1q','p1m',paper),('pnq','pn1m',story)):
    b=(F/(old+'.ids')).read_bytes(); a=list(struct.unpack('<%di'%AT,b[:4*AT])); a=a[:AT-len(q)]+list(q); assert a[:MARK]==list(struct.unpack('<%di'%MARK,b[:4*MARK])) and len(a)==AT and len(q)<128
    (O/(name+'.ids')).write_bytes(struct.pack('<%di'%AT,*a)); print(name,'starts',repr(T.decode(a[:12],skip_special_tokens=False)),'...',repr(T.decode(a[-90:],skip_special_tokens=False)))
print('q-trial',repr(T.decode(v[:20],skip_special_tokens=False)),'...',repr(T.decode(v[-60:],skip_special_tokens=False)))
