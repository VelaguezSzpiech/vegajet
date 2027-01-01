from replay import *
import random
rng=random.Random(8781)
for _ in range(5000):
 n=rng.randrange(1,105);vocab=rng.randrange(1,21)
 h=[rng.randrange(vocab) for j in range(n)]
 p=rng.randrange(vocab);a=predict(np.array(h,np.int32),p,n//2)
 best=0
 for width in range(1,33):
  query=(h+[p])[-width:]
  followers=[h[i+width]for i in range(len(h)-width)if h[i:i+width]==query]
  if not followers:break
  best=width;mode=Counter(followers[::-1]).most_common(1)[0][0];last=followers[-1]
 for threshold in (1,2,3,4,5):
  assert (f'L{threshold}'in a)==(best>=threshold)
  if best>=threshold:assert a[f'L{threshold}']==mode and a[f'R{threshold}']==last
print('PASS 5000 randomized histories. Literal extension and tie selection agree with an independent forward iterator.')
