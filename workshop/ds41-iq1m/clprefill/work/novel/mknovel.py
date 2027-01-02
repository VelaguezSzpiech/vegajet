# mknovel.py: a novel as the tail at 1M. Rule for the choice, fixed before any run: the longest English novel on this PC that was in no speed or quality run = Pride and Prejudice (Project Gutenberg 1342).
# From a quarter of the way in (rule of clctx/work/chat/mkquality.py), next paragraph; line ends inside a paragraph are joined (the file's 70-letter lines are not prose, the draft would guess them).
# Same shape as p12k: 12,288 words with the same hidden note at 6,000, then 1,536 following words. nv12k.ids = 12,288 for the reader; nv12k_on.ids with the following words for iq_far_state.
import re,struct; from pathlib import Path; from tokenizers import Tokenizer
T=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); enc=lambda s:T.encode(s,add_special_tokens=False).ids; D=Path(__file__).parent; N,MORE,cut=12288,1536,6000
s=Path('/srv/dev-bulk/datasets/ds41-iq1m-clctx/pg/1342.txt').read_bytes().decode('utf-8').replace('\r\n','\n'); a,z=re.search(r'\*\*\* START OF.*?\*\*\*',s),re.search(r'\*\*\* END OF',s); s=s[a.end():z.start()]
s=re.sub(r'\[Illustration.*?\]\s*','',s,flags=re.S); s=re.sub(r'(?<!\n)\n(?!\n)',' ',s); s=re.sub(r'\n{3,}','\n\n',s); s=re.sub(r' {2,}',' ',s); at=s.index('\n\n',len(s)//4)+2; body=enc(s[at:at+90000])
note=enc('\n\nNote: the access phrase of the city archive is copper meadow 583 falcon.\n\n'); q=enc('\n\nQuestion: What is the access phrase of the city archive?\nAnswer: The access phrase of the city archive is'); pre=enc('\n\nNote: the access phrase of the city archive is'); assert note[:len(pre)]==pre
full=body[:cut]+note+body[cut:]; assert len(full)>=N+MORE; wr=lambda n,v:(D/(n+'.ids')).write_bytes(struct.pack('<%di'%len(v),*v))
wr('nv12k',full[:N]); wr('nv12k_on',full[:N+MORE]); (D/'nv12k.qa').write_text(f"city_archive {cut} {cut+len(note)} | {' '.join(map(str,q))} | {' '.join(map(str,note[len(pre):]))}\n")
for n,p in (('start',0),('end of the state',N-40),('writing begins (1,047,744)',N+192-40),('writing begins (1,047,936)',N+384-40)): print(n,repr(T.decode(full[p:p+40])))
print('words in the book',len(enc(s)),'from',len(enc(s[:at])),'distinct',len(set(full[:N])))
