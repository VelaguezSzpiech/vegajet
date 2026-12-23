# SPDX-License-Identifier: AGPL-3.0-only
"""CPU calibration sidecar for vj_fp8_pack --q3-qronos.

Immediately after `batch = reap.prepare(layer, states)` in the teacher:
    dump_hessian(out, i, batch.x[:nt].numpy())
Use only calibration rows of the existing post-FFN-norm host buffer, not probes,
residuals, or routed/repeated rows. No device work or saved activation stream.

layer_XX_H.bin (little endian): <4sIIII = VJH1, zero-based layer, logical
input width, block width 16, row count. Then, in increasing input order,
136 float32 values per block: lower triangle of L in row order, including
its diagonal. L L.T = X_block.T @ X_block / tokens + ridge * I.
"""
from pathlib import Path
import struct

import numpy as np


def dump_hessian(directory, layer, x):
    """Write one fresh VJH1 file, with scratch bounded independently of token count."""
    n = 16
    tokens, width = x.shape
    if not tokens or not width or width % 64 or x.dtype.kind != 'f':
        raise ValueError('need nonempty floating [tokens, g64-aligned width]')
    gram = np.zeros((width // n, n, n), dtype=np.float64)
    for start in range(0, tokens, 1024):
        chunk = x[start:start + 1024].reshape(-1, width // n, n)
        blocks = np.ascontiguousarray(chunk.transpose(1, 0, 2), dtype=np.float32)
        gram += blocks.transpose(0, 2, 1) @ blocks
    gram /= tokens
    diag = np.arange(n)
    gram[:, diag, diag] += .01 * max(gram[:, diag, diag].mean(), 1e-12)
    i, j = np.tril_indices(n)
    triangle = np.linalg.cholesky(gram)[:, i, j].astype('<f4')
    if not np.isfinite(triangle).all():
        raise ValueError('nonfinite Cholesky factor')
    header = struct.pack('<4sIIII', b'VJH1', layer, width, n, tokens)
    path = Path(directory) / f'layer_{layer:02}_H.bin'
    with path.open('xb') as f:
        f.write(header)
        f.write(triangle.tobytes())
    return path
