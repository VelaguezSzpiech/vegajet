# SPDX-License-Identifier: AGPL-3.0-only
"""Guard the frozen runner boundary; runtime refusal behavior is exercised by the KFD mocks."""
from pathlib import Path
import re
import unittest


class BenchTeardown(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (Path(__file__).resolve().parents[1] / 'cli/bench.cpp').read_text()
        cls.code = re.sub(r'\s+', ' ', re.sub(r'//[^\n]*', '', source))

    def test_integer_benches(self):
        for name in ('run_ornith_ar_bench', 'run_ornith_gemv_ab_bench'):
            with self.subTest(name=name):
                self.assertEqual(self.code.count('ornith::' + name + '('), 1)
                self.assertRegex(self.code,
                    r'const auto before = kfd::Device::release_refusal_count\(\); '
                    r'const int rc = ornith::' + name + r'\(hsaco_dir\); '
                    r'if \(kfd::Device::teardown_verified\(before\)\) return rc; '
                    r'std::fprintf\(stderr, "[^"]+"\); return 3;')

    def test_result_rejected_before_serialization(self):
        self.assertEqual(self.code.count('ornith::run_ornith_gpu('), 1)
        self.assertRegex(self.code,
            r'const auto before = kfd::Device::release_refusal_count\(\); '
            r'auto m = ornith::run_ornith_gpu\([^;]+\); '
            r'if \(!kfd::Device::teardown_verified\(before\)\) \{ m.ok = false; m.error = "[^"]+"; \} '
            r'if \(!json_out.empty\(\)\) \{ [^{}]+rec.executed = m.ok; rec.error = m.error; '
            r'[^{}]+\} if \(!m.ok\) \{ [^{}]+return finish\(3\);')


if __name__ == '__main__':
    unittest.main()
