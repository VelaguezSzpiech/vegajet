#!/usr/bin/env python3
"""CPU only. Extract gfx906 limits for test_hy41_synth_wait from the actual bundle."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import vj_strict_gate as gate


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main(root):
    seen = set()
    for line in (root/'SHA256SUMS').read_text().splitlines():
        digest, n, filename = line.split()
        require(Path(filename).name == filename and filename.endswith('.hsaco'), filename)
        path = root / filename
        data = path.read_bytes()
        require(len(data) == int(n) and hashlib.sha256(data).hexdigest() == digest, filename)
        notes = subprocess.check_output([gate._llvm_tool('llvm-readelf'), '--notes', str(path)], text=True)
        limits = dict((k, int(v)) for v, k in re.findall(r'\.max_flat_workgroup_size:\s*(\d+)\s+\.name:\s*(\w+)', notes))
        metadata = gate.parse_amdhsa_notes(str(path))
        require(metadata and len(limits) == len(metadata), 'incomplete metadata: '+filename)
        for k in metadata:
            name = k['name']
            require(name not in seen and k['wavefront'] == 64, name)
            require(not (k['scratch'] or k['sgpr_spill'] or k['vgpr_spill']), name)
            seen.add(name)
            print(name, k['vgpr'], k['sgpr'], k['lds'], limits[name])
    require(seen, 'empty bundle')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
