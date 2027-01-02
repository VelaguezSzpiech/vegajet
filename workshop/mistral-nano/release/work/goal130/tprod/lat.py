from pathlib import Path
src=Path('../all8/latent.hip').read_text()
s='''// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#include "ops/kernels/m5n/vj_m5n_row_i8.hiph"
''' +src[src.index('extern "C"'):]
Path('vj_m5n_latent_i8.hip').write_text(s.replace('row_int8::fetch','row8::Exchange<256>::fetch'))
