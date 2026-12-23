import base64
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vj_m5n_bench as bench  # noqa: E402

FAKE = """#!{py}
import json, sys
spec = sys.argv[sys.argv.index('--spec') + 1]
for line in open(sys.argv[sys.argv.index('--prompts') + 1]):
    p = json.loads(line)
    ids = list(range(p['max_new']))
    if spec == 'mtp' and {break_mtp}:
        ids[1] = 99999
    print('VJ_M5N_RESULT ' + json.dumps(dict(id=p['id'], prompt_tokens=len(p['ids']), prefill_ms=10.0,
          ids=ids, decode_ms=100.0, drafted=10 if spec == 'mtp' else 0, accepted=7 if spec == 'mtp' else 0,
          k_hist=[0, 0, 0, 1])))
"""


class BenchTest(unittest.TestCase):
    def run_bench(self, break_mtp):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            engine = d / "engine"
            engine.write_text(FAKE.format(py=sys.executable, break_mtp=break_mtp))
            engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
            prompts = d / "p.jsonl"
            prompts.write_text(json.dumps({"id": "a", "ids": [1, 2, 3, 4], "max_new": 5}) + "\n")
            rc = bench.main(["--engine", str(engine), "--pack", "x", "--prompts", str(prompts),
                             "--out", str(d / "out"), "--reps", "2"])
            return rc, json.loads((d / "out" / "result.json").read_text())

    def test_pass(self):
        rc, res = self.run_bench(False)
        self.assertEqual(rc, 0)
        row = res["rows"][0]
        self.assertAlmostEqual(row["prefill_tok_s"], 400.0)
        self.assertAlmostEqual(row["raw_tok_s"], 40.0)
        self.assertAlmostEqual(row["acceptance"], 0.7)

    def test_parity_failure(self):
        rc, res = self.run_bench(True)
        self.assertEqual(rc, 2)
        self.assertIn("diverges", res["failures"][0])

    def test_tokenizer_merges(self):
        vocab = [bytes([i]) for i in range(256)] + [b"he", b"hell", b"ll", b"hello", b" w"]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tekken.json")
            Path(path).write_text(json.dumps({
                "config": {"default_vocab_size": len(vocab) + 2, "default_num_special_tokens": 2},
                "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode()} for i, b in enumerate(vocab)],
                "special_tokens": [{"rank": 1, "token_str": "<s>"}]}))
            tok = bench.Tekken(path)
            self.assertEqual(tok.encode("hello w"), [1, 259 + 2, 260 + 2])


if __name__ == "__main__":
    unittest.main()
