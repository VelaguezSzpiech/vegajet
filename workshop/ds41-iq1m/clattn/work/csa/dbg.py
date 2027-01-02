import re
s=open('../../src/ops/kernels/vj_ds41_iq1m_csa_quad.hip').read()
s=s.replace("        const bool up = s > b;","        if (blockIdx.x == 0) { gp<float>(a.workspace)[(g * 2u) * 256u + tid * 2u - 0u] = s; gp<float>(a.workspace)[(g * 2u) * 256u + tid * 2u + 1u] = b; }\n        const bool up = s > b;")
i=s.index("    // Values. A row that sets"); s=s[:i]+"    return;\n"+s[i:]
open('../../src/ops/kernels/zz_dbg.hip','w').write(s)
