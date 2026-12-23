#!/usr/bin/env python3
"""Write samples/LOCK.json from the sample manifests. Sealing never changes the reviewed trust anchor."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import weight_sim


def seal(root):
    root = Path(root)
    models = {p.name: hashlib.sha256((p/'MANIFEST.json').read_bytes()).hexdigest() for p in sorted(root.iterdir()) if p.is_dir()}
    raw = (json.dumps(dict(schema_version=1, models=models), indent=2, sort_keys=True) + '\n').encode()
    (root/'LOCK.json').write_bytes(raw)
    anchor = hashlib.sha256(raw).hexdigest()
    for model in models:  # inventory, sizes, hashes and the spec binding must hold before anyone reviews the digest
        weight_sim.load(model, root, anchor)
    return anchor


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples-dir', type=Path, default=weight_sim.SAMPLES)
    print(f'Sealed. Review engine/weight_sim.py SAMPLES_LOCK_SHA256: {seal(p.parse_args().samples_dir)}')
