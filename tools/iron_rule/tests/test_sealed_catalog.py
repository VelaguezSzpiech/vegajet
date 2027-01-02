#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generated static tile recommendations must match their sealed inputs."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from engine import registry
from l2_lds_tile_optimizer import optimize_all


class SealedCatalog(unittest.TestCase):
    def test_inventory_and_current_tile_generator(self):
        registry.snapshot(ROOT / 'specs')
        f = ROOT / 'specs' / 'baselines' / 'optimal_tiles.json'
        expected = json.dumps(optimize_all(), indent=2, sort_keys=True, allow_nan=False) + '\n'
        self.assertEqual(f.read_text(encoding='utf-8'), expected,
                         'sealed tile catalog is stale; regenerate and review rather than bypassing seals')


if __name__ == '__main__':
    unittest.main()
