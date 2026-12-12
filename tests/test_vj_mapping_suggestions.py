"""Offline, review-only mapping suggestions. No model acceptance authority."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

TOOL = Path(__file__).resolve().parents[1] / 'tools' / 'vj_mapping_suggestions.py'


class MappingSuggestions(unittest.TestCase):
    def setUp(self):
        self.role = dict(name='token_embd.weight', required=True, shapes_ne=[[32, 0]], allowed_types=[2])
        self.tensor = dict(name='model.embed_tokens.weight', shape_ne=[32, 7], ggml_type=2)

    def run_case(self, expected, observed):
        doc = dict(schema_version=1, expected=expected, observed=observed)
        result = subprocess.run([sys.executable, '-B', str(TOOL)], text=True, input=json.dumps(doc),
                                capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        self.assertIs(out['review_only'], True)
        return out

    def test_one_verified_role(self):
        out = self.run_case([self.role], [self.tensor])
        self.assertEqual(out['suggestions'], [{'source': self.tensor['name'], 'target': self.role['name']}])

    def test_collisions_and_unknowns(self):
        for fields in [dict(shape_ne=[32]), dict(shape_ne=[64, 7]), dict(ggml_type=0), dict(ggml_type=True),
                       dict(ggml_type=987), dict(name='arbitrary.embed_tokens.weight')]:
            with self.subTest(fields=fields):
                out = self.run_case([self.role], [dict(self.tensor, **fields)])
                self.assertFalse(out['suggestions'])
                self.assertTrue(out['unresolved'])
        for name in ['transformer.wte.weight', self.role['name'], self.tensor['name']]:
            self.assertFalse(self.run_case([self.role], [self.tensor, dict(self.tensor, name=name)])['suggestions'])
        for roles in [[self.role, self.role], [dict(self.role, shapes_ne=[[32, 0], [32, 7]])],
                      [dict(self.role, allowed_types=[])], [dict(self.role, shapes_ne=[[0, 7]])]]:
            bad = dict(self.tensor, shape_ne=[31, 7]) if roles[0]['shapes_ne'] == [[0, 7]] else self.tensor
            self.assertFalse(self.run_case(roles, [bad])['suggestions'])
