import sys, numpy as np
sys.path.insert(0, '/srv/dev-bulk/builds/m5n/mtp-prefill/src/tools/m5n')
from m5n_oracle import Model, open_checkpoint
m = Model(open_checkpoint('synth6m.gguf'), cache_gb=8, taps=False)
m.int8_act = True
ids = [int(t) for t in open('ids.txt').read().split(',')]
h_got, h_prev = np.load('probe/mtp_h.npy'), np.load('probe/mtp_h_prev.npy')
st, cos = {}, []
for p in range(len(h_got)):
    h, _ = m.mtp_step(ids[p], h_prev[p].astype(np.float32), st)
    cos.append(float(h @ h_got[p] / (np.linalg.norm(h) * np.linalg.norm(h_got[p]))))
print('mtp rows', len(cos), 'min cos %.6f' % min(cos), ' '.join('%.5f' % c for c in cos))
ref = np.load('ref40/final.npy')
p_ = h_prev[1:]; r_ = ref[:len(p_)]
print('h_prev vs oracle trunk min cos %.6f' % min(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(p_, r_)))
