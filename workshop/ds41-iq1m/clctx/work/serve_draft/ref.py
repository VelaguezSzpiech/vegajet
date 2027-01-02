import sys,struct,glob,jinja2,tokenizers
from jinja2.sandbox import ImmutableSandboxedEnvironment
b=open(glob.glob('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*00001-of-00005.gguf')[0],'rb').read(20000000)
k=b'tokenizer.chat_template'; i=b.find(k)+len(k)+4; n=struct.unpack('<Q',b[i:i+8])[0]; tpl=b[i+8:i+8+n].decode()
def rx(m): raise Exception(m)
env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols']); env.globals['raise_exception']=rx; t=env.from_string(tpl)
tok=tokenizers.Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json')
D=[[('user','Hello world')],[('system','You are brief.'),('user','Wie heißt du?\n\n  x = 1;')],[('user','Say 12345 + 1'),('assistant','12346'),('user','And \U0001F600 again?')],[('system','S'),('user','a'),('assistant','b'),('user','c'),('assistant','d\n'),('user','for (int i=0;i<10;i++) {}\t# end')]]
own=[list(map(int,l.split())) for l in open(sys.argv[1]) if l[0].isdigit()]; j=0; bad=0
for d in D:
    for th in (False,True):
        s=t.render(messages=[{'role':a,'content':c} for a,c in d],add_generation_prompt=True,bos_token='<｜begin▁of▁sentence｜>',eos_token='<｜end▁of▁sentence｜>',thinking=th)
        ref=tok.encode(s,add_special_tokens=False).ids; ok=ref==own[j]; bad+=not ok; print('same' if ok else 'DIFFERENT',th,len(ref),len(own[j]))
        if not ok: print('  template:',repr(s)[:300]); print('  own     :',repr(tok.decode(own[j],skip_special_tokens=False))[:300])
        j+=1
print('bad',bad)
