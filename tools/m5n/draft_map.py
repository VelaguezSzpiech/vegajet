"""Generate a sorted draft-only subset from local text. No private prompts or training."""
from collections import Counter
import argparse, pathlib
from m5n_tok import Tekken

def ranked(counts, n, vocab):
    if n not in (32768, 65536) or n > vocab:
        raise ValueError("expected 32K or 64K subset")
    # Keep control tokens. Ties and unseen rows use Tekken merge rank.
    rows = sorted(range(1000, vocab), key=lambda i: (-counts[i], i))
    return sorted(list(range(1000)) + rows[:n-1000])

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer',required=True)
    p.add_argument('--size',type=int,default=65536)
    p.add_argument('text',nargs='+',type=pathlib.Path)
    a=p.parse_args()
    tok=Tekken(a.tokenizer)
    counts=Counter()
    for path in a.text:
        counts.update(tok.encode(path.read_text(encoding="utf-8")))
    print(*ranked(counts,a.size,262144),sep='\n')
