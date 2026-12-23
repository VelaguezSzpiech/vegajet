# SPDX-License-Identifier: AGPL-3.0-only
# numpy reads the npz the C++ writer produced (skipped, rc 77, when numpy is absent).
import sys
try:
    import numpy as np
except ImportError:
    sys.exit(77)
g = np.load(sys.argv[1])
assert sorted(g.files) == ["h_layer_0", "h_layer_0_decode0", "tokens"], g.files
assert g["h_layer_0"].shape == (1, 5, 4) and g["h_layer_0"].dtype == np.float32
assert g["h_layer_0_decode0"].shape == (1, 1, 4, 5)
assert abs(float(g["h_layer_0"].reshape(-1)[3]) - (3 * 0.5 - 3.0)) < 1e-6
assert list(g["tokens"]) == [0, 7, 9] and g["tokens"].dtype == np.int32
print("numpy reads the npz: OK")
