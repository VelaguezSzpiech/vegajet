#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Rung 2a lockstep guard: the kept-slot bodies of the dynamic-k FITQ kernels
must stay token-identical to the stock kernels they shadow.

ops/kernels/vj_ds41_fitq_dynk.hip copies three stock bodies between
`// --- lockstep: <file> <symbol> ---` and `// --- end lockstep ---`. The only
permitted edit is the trailing `*renorm` on the two final down stores (exactly
1.0f on the identity / parity arm). If a stock kernel changes, this test fails
until the copy is refreshed, so the MIN=6 parity arm can never silently drift.
"""
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
KDIR = ROOT / "ops" / "kernels"
DYNK = KDIR / "vj_ds41_fitq_dynk.hip"
BLOCK = re.compile(r"// --- lockstep: (\S+) (\S+) ---\n(.*?)// --- end lockstep ---", re.S)


def norm_lines(text):
    out = []
    for line in text.splitlines():
        line = re.sub(r"//.*", "", line).strip()
        if line:
            out.append(re.sub(r"\s+", " ", line))
    return out


def function_body(path, symbol):
    src = path.read_text()
    m = re.search(r"void\s+" + re.escape(symbol) + r"\s*\(", src)
    if not m:
        raise AssertionError(f"{symbol} not found in {path.name}")
    i = src.index("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[i + 1:j]
    raise AssertionError(f"unbalanced body for {symbol}")


def contains_run(hay, needle):
    n = len(needle)
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


class DynkLockstep(unittest.TestCase):
    def test_blocks(self):
        blocks = BLOCK.findall(DYNK.read_text())
        self.assertEqual(
            sorted((f, s) for f, s, _ in blocks),
            sorted([("vj_ds41_fitq_t3_gu_m.hip", "vj_ds41_fitq_gu_bridge_m"),
                    ("vj_ds41_fitq_down_h128.hip", "vj_ds41_fitq_down_h128"),
                    ("vj_ds41_fitq_raw_down_h128.hip", "vj_ds41_fitq_raw_down_h128")]))
        for fname, symbol, body in blocks:
            with self.subTest(symbol=symbol):
                copy = norm_lines(body)
                renorm = [k for k, line in enumerate(copy) if "*renorm" in line]
                if "down" in symbol:
                    self.assertEqual(len(renorm), 2, "exactly two renormalised output stores")
                    for k in renorm:
                        self.assertTrue(copy[k].endswith(")*renorm;"), copy[k])
                        copy[k] = copy[k][:-len("*renorm;")] + ";"
                else:
                    self.assertEqual(renorm, [], "the bridge is not renormalised")
                stock = norm_lines(function_body(KDIR / fname, symbol))
                self.assertGreater(len(copy), 8)
                self.assertTrue(contains_run(stock, copy),
                                f"{symbol}: lockstep copy diverged from {fname}")
                # The copy must reach the stock function's terminal drain.
                self.assertEqual(stock[-1], copy[-1])

    def test_dropped_paths_touch_no_hbm_tiles(self):
        src = DYNK.read_text()
        for part in ("VJ_DYNK_PART == 2", "VJ_DYNK_PART == 3", "VJ_DYNK_PART == 4"):
            seg = src.split(part, 1)[1]
            drop = seg[seg.index("if (!fitq_dynk::live(d, slot))"):]
            drop = drop[:drop.index("return;")]
            for forbidden in ("select_slot", "image(", "m1_fetch", "inverse(", "payload("):
                self.assertNotIn(forbidden, drop, f"{part}: dropped path reads {forbidden}")
        gu = src.split("VJ_DYNK_PART == 1", 2)[2].split("#elif", 1)[0]
        self.assertIn("if (live(d, slot)) fitq_hdr::gu_band(", gu)


if __name__ == "__main__":
    unittest.main()
