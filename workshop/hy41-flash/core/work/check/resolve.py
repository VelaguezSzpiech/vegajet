import re,sys
def hunks(f): return re.split(r'(<<<<<<< HEAD\n.*?>>>>>>> hy41/synth\n)',open(f).read(),flags=re.S)
def sides(h): m=re.match(r'<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> hy41/synth\n',h,re.S); return m[1],m[2]
def resolve(f,pick):
    p=hunks(f); n=0
    for i in range(1,len(p),2): o,t=sides(p[i]); p[i]=pick(n,o,t); n+=1
    open(f,'w').write(''.join(p)); print(f,n,'hunks')
