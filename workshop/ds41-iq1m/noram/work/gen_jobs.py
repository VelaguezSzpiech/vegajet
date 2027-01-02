from tokenizers import Tokenizer; from problems import P; import os
t=Tokenizer.from_file('$MNT/e/models-test/deepseek-v4.1-flash-1214/tokenizer.json'); W=os.getcwd()
ref=open('../../draft/prompts.txt').readline().split()[2:]; txt=t.decode([int(x) for x in ref][2:-2])
assert [0,128803]+t.encode(txt,add_special_tokens=False).ids+[128804,128822]==[int(x) for x in ref],'chat format'
with open('jobs.txt','w') as f:
    for arm,k in (('full','-'),('k83',W+'/k83.place'),('giga',W+'/giga.place')):
        for n,p,_ in P: ids=[0,128803]+t.encode(p,add_special_tokens=False).ids+[128804,128822]; print(arm,n,k,len(ids),*ids,file=f)
print('60 jobs')
