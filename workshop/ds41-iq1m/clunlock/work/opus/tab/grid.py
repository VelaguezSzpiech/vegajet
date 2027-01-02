import re
s=open('/srv/dev/projects/ds41-iq1m/clunlock/src/core/ggml_iq_tables.hpp').read()
i=s.index('iq1s_grid_u16'); b=s[s.index('{',i)+1:s.index('}',i)]
v=[int(x,0) for x in re.findall(r'0x[0-9a-fA-F]+|\d+',b)][:2048]
G=[tuple(((x>>(2*k))&3)-1 for k in range(8)) for x in v]
