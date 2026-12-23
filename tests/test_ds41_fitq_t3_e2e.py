# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the CLI on real tiles, then the TP3 binder on a sparse Arch C pack."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

from test_q3_qronos import synthetic, dump_hessian, activations


def main(packer, ledger, recipe, schedule):
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        root = Path(tmp).resolve()
        shard = synthetic(root)
        prior = dump_hessian(root, 2, activations(128)[0])
        keep = root / 'keep.json'
        keep.write_text(json.dumps({'n_expert': 1, 'layers': [{'layer': 2, 'keep': [0]}]}))
        cmd = [packer, shard, '--fmt', 'fitq_t3', '--expert-keep-list', keep, '--threads', '2']
        def pack(name, flags):
            args = [*cmd, *flags, '--out', root / name]
            for option in ([], ['--write-index'], ['--verify-index']):
                subprocess.run([*args, *option], check=True, stdout=subprocess.DEVNULL)
            payload = (root / name / 'pack-0000.vjdata').read_bytes()
            assert len(payload) == 3 * 6400
            return [payload[i:i+6400] for i in range(0, len(payload), 6400)]
        base = pack('base', [])
        # Original full-width score/id search, including first-on-tie order.
        assert hashlib.sha256(b''.join(base)).hexdigest() == (
            '2a4000f3196261522944065cee0801a45429df35c6e90d2c6779cf1e6629c8d5')
        weighted = pack('weighted', ['--q3-qronos', root])
        assert [x != y for x, y in zip(base, weighted)] == [True, False, True]
        prior.write_bytes(prior.read_bytes()[:-1])
        assert subprocess.call([*cmd, '--q3-qronos', root, '--plan-only']) != 0
        return subprocess.call([ledger, recipe, schedule, 'C', '--fitq-t3', root / 'weighted'])


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
