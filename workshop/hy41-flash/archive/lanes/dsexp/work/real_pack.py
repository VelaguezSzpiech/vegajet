# Read first 18 experts, shard 0 of one verified part-1 tensor, raw blocks for the packed kernel test.
import contextlib, os, sys
from pathlib import Path
model, case = sys.argv[1:]
assert (Path(model).parent / 'VERIFIED-PART1').is_file()
with contextlib.redirect_stdout(sys.stderr):
    exec(compile(Path('real_offs.py').read_text(), 'real_offs.py', 'exec'))
base = (o + 31) // 32 * 32
fmt, down = int(case[:2]), int(case[-1])
bb = {23:136, 21:110, 22:82, 18:98, 16:66}[fmt]
layer = ({18:2, 21:10, 23:20} if down else {16:1, 22:6, 18:16, 21:19, 23:30})[fmt]
names = ['down'] if down else ['gate', 'up']
starts = []
for m in names:
    [(off, dims, t)] = [(off, dims, t) for off, n, dims, t in L if n == f'blk.{layer}.ffn_{m}_exps.weight']
    assert dims in ([1536, 1536, 512], [1536, 1536, 512, 1]) and t == fmt
    starts.append(base + off)
print('real:', case, 'layer', layer, starts, file=sys.stderr)
fd = os.open(model, os.O_RDONLY)
stride = 1536 * 6 * bb
for e in range(18):
    take = stride if down else stride // 3
    blocks = [os.pread(fd, take, start + e * stride) for start in starts]
    assert all(len(q) == take for q in blocks)
    for r in range(1536 if down else 512):
        for q in blocks:
            sys.stdout.buffer.write(q[r * 6 * bb:(r * 6 + (2 if down else 6)) * bb])
os.close(fd)
