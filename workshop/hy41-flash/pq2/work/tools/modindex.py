"""modindex.py MODDIR: module, kernel, argument bytes (kernarg segment) of every code object, from its metadata"""
import re, subprocess, sys, pathlib
for f in sorted(pathlib.Path(sys.argv[1]).glob('*.hsaco')):
    t = subprocess.run(['/opt/rocm-6.4.1/lib/llvm/bin/llvm-readelf', '--notes', str(f)], capture_output=True, text=True, check=True).stdout
    for part in re.split(r'\n  - \.a', t)[1:]:
        n, k = re.search(r'\n    \.name:\s+(\S+)', part), re.search(r'\.kernarg_segment_size:\s+(\d+)', part)
        if n and k: print(f.name, n[1].strip("'"), k[1], k[1])
