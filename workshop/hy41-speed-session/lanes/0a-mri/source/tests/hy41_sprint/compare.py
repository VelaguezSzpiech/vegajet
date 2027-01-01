"""Compare complete server engine streams, not truncated cert.py text or timings."""
from pathlib import Path
import re
import sys


def streams(path, count):
    text = Path(path).read_text()
    ids = re.findall(r'^case ask-([a-f0-9]+): (\d+) tokens in, out: ([0-9 ]+)$', text, re.M)
    bits = re.findall(r'^BITS entry 0 case ask-([a-f0-9]+): (\d+) best logits, hash ([a-f0-9]{16})$', text, re.M)
    if len(ids) != count or len(bits) != count or 'SPRINT PASS ' not in text:
        raise ValueError(f'{path}: incomplete run ({len(ids)} cases, {len(bits)} hashes)')
    result = []
    for (a, prompt, words), (b, n, digest) in zip(ids, bits):
        if a != b or not words.strip():
            raise ValueError('missing tokens or mismatched request IDs')
        result.append((int(prompt), tuple(map(int, words.split())), int(n), digest))
    return result


def compare(a, b, count):
    left, right = streams(a, count), streams(b, count)
    for i, (x, y) in enumerate(zip(left, right)):
        if x != y:
            first = next((k for k, (u, v) in enumerate(zip(x[1], y[1])) if u != v), None)
            raise ValueError(f'case {i}: inputs {x[0]}/{y[0]}, tokens {len(x[1])}/{len(y[1])}, '
                             f'first mismatch {first}, best logits {x[2:]}/{y[2:]}')
    print('PASS tokens and best logits:', [(x[0], len(x[1]), x[3]) for x in left])


if __name__ == '__main__':
    compare(sys.argv[1], sys.argv[2], int(sys.argv[3]))
