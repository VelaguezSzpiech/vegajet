"""flips.py ARM...: which best tokens differ from base, and how close the two best logits of base were there"""
import sys, numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/pq/src/tools'); import hy41_golden as g
O = '/srv/ai/work/hy41-pq/nudge/'
for c in ['en', 'de', 'code', 'tool', 'long_a', 'long_b']:
    B = g.read(O+'base/'+c+'.hyg')
    for a in sys.argv[1:]:
        X = g.read(O+a+'/'+c+'.hyg')
        for k in X:
            if k[0] == 'argmax' and int(X[k][0]) != int(B[k][0]):
                l = B[('logits',)+tuple(k[1:])].astype(float).ravel(); s = np.sort(l)[::-1]; print(a, c, k[1:], int(B[k][0]), '->', int(X[k][0]), f'gap of the two best in base {s[0]-s[1]:.4f}, spread of logits {l.std():.2f}')
