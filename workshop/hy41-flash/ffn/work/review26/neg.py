import re
L=open('out/bundle/trace.txt').read().split('\n'); 
# planted: from position 128 on, one same_vals launch writes its count where the next launch (values) reads its input: lat
for i,l in enumerate(L):
    if ' 5 128' in l[:0]: pass
    if l.startswith('D 128 1 ') and 'same_vals_window' in l:
        q=l.split(' '); ex=q[8].split(','); w=[e for e in ex if e[0]=='w']; print(ex)
        q[8]=','.join(ex[:-1]+['w'+w[0][1:].split(':')[0]+':64']); L[i]=' '.join(q); break
open('out/neg1.txt','w').write('\n'.join(L))
L=open('out/bundle/trace.txt').read().split('\n'); g=None
for i,l in enumerate(L):
    if l.startswith('D 128 1 ') and '|qa+gate+kv_a' in l: g=[e for e in l.split(' ')[8].split(',') if e[0]=='w'][1]
    if g and l.startswith('D 128 1 ') and '|q_b' in l:
        q=l.split(' '); q[8]+=','+g; L[i]=' '.join(q); break
open('out/neg2.txt','w').write('\n'.join(L))
