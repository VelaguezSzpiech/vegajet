import re

with open("/srv/dev-bulk/vj-ds41-swarm/repo/ops/kernels/vj_dspark_ultra_v3.hip", "r") as f:
    code = f.read()

print("Length of source:", len(code))
