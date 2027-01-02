#!/usr/bin/env python3
"""hy41_split_inputs.py DUMP.hyg POS OUT   Inputs of the attention half (attn_norm) of all 42 layers from an engine dump, f32[42][3072]."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy41_golden
d = hy41_golden.read(sys.argv[1]); p = int(sys.argv[2])
miss = [l for l in range(42) if ('attn_norm', l, p) not in d]
v = [d.get(('attn_norm', l, p), d.get(('attn_norm', 1, p))) for l in range(42)]
np.stack(v).astype(np.float32).tofile(sys.argv[3]); print('missing layers (input of layer 1 used):', miss, 'max', np.abs(np.stack(v)).max())
