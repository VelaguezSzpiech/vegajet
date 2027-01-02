#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pipe two sets of four independently rendered coding prompts to CPU tests."""
import argparse
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'determinism'))
from cases import module, fingerprint  # noqa: E402


def main(project, pack):
    if sys.stdout.isatty():
        raise ValueError('supply the host proof pipe')
    root = project / 'spg/src'
    client = module(root / 'tests/hy41_sprint/session_client.py')
    original = module(pack / 'hy41_text.py')
    unified = module(Path(__file__).resolve().parents[1] / 'hy41_text.py')
    base = original.Chat(), original.Tokenizer()
    new = unified.Chat(), unified.Tokenizer(str(pack / 'tokenizer.json'))
    os.chdir(root)
    expected = ((2633, 2696, 2656, 3163), (3497, 3396, 6468, 5835))
    seen = set()
    for turn, lengths in enumerate(expected, 1):
        for label, length in zip('ABCD', lengths, strict=True):
            path, = (project / 'sprint-1227b/sessions').glob(f'*-{label}.jsonl')
            m = client.turns(path)[turn]
            data = [tok.encode(chat.render(m, client.TOOLS, 'high')) for chat, tok in (base, new)]
            digest, _ = fingerprint(tuple(data[0]))
            if data[0] != data[1] or len(data[0]) != length or digest in seen:
                raise ValueError(f'wrong prompt or duplicate {label}{turn}')
            seen.add(digest)
            print(f'INPUT {label}{turn} length={length} sha256={digest}', file=sys.stderr)
            sys.stdout.buffer.write(struct.pack(f'<{length + 1}I', length, *data[0]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('pack', type=Path)
    args = parser.parse_args()
    main(args.project.resolve(), args.pack.resolve())
