"""CPU check of the executable byte budget used by the combined proof."""
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import json
import sys

folder = Path(sys.argv[1])
files = set()
total = 0
for line in (folder / 'SHA256SUMS').read_text().splitlines():
    digest, length, name = line.split()
    elf = (folder / name).read_bytes()
    if name in files or len(elf) != int(length) or sha256(elf).hexdigest() != digest:
        sys.exit(f'FAIL manifest: {name}')
    files.add(name)
    if elf[:6] != b'\x7fELF\x02\x01':
        sys.exit(f'FAIL ELF: {name}')
    offset, = unpack_from('<Q', elf, 32)
    stride, count = unpack_from('<HH', elf, 54)
    headers = [unpack_from('<IIQQQQQQ', elf, offset+i*stride) for i in range(count)]
    loads = [h for h in headers if h[0] == 1]
    low = min(h[3] for h in loads)
    size = (max(h[3]+h[6] for h in loads)-low+4095) & ~4095
    for h in loads:
        if not size or h[2]+h[5] > len(elf) or h[5] > h[6] or h[3]-low+h[6] > size:
            sys.exit(f'FAIL PT_LOAD: {name}')
    total += size
budget = json.loads(Path(__file__).with_name('p.json').read_text())['after']['extra_bytes']
if len(files) != 108 or files != {p.name for p in folder.glob('*.hsaco')} or budget != [total] * 3:
    sys.exit('FAIL bundle or byte budget differs; reprice before use')
print(f'PASS {len(files)} executable images, all manifest hashes and PT_LOAD bounds, {total} bytes/rank')
