#!/usr/bin/env python3
"""Write the pruned, dequantised source weights as <name>.npy (same format the C++ runner must dump)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ref_model as R
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
m = R.build("src", True)
for k, v in m.W.items(): np.save(os.path.join(out, k + ".npy"), np.asarray(v, np.float32))
print(len(m.W), "tensors ->", out)
