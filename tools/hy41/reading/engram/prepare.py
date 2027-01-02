# SPDX-License-Identifier: AGPL-3.0-only
"""Build-only: expose native local lambdas verbatim; tokenize public repo prose/code."""
from pathlib import Path
import sys

src = Path('source/tools')
sys.path.insert(0, str(src / 'hy41_live'))
from hy41_text import Tokenizer


def cut(text, first, after):
    assert text.count(first) == 1, first
    start = text.index(first)
    return text[start:text.index(after, start)]


rows = (src / 'hy41_engine_rows.inc').read_text()
engine = (src / 'hy41_engine.cpp').read_text()
Path('lookup.inc').write_text(
    cut(rows, '        const bool from_ram = A.ram', '        for (uint32_t m = 0; m < k; ++m) {') +
    cut(rows, '        const auto look_up =', '        if (!A.soon) look_up();'))
Path('decode.inc').write_text(cut(rows, '                std::vector<float> row(16u * 96u);', '                waited +='))
Path('single.inc').write_text(cut(engine, '    const auto prep_reads =', '    const auto decode_slot ='))
text = Path(__file__).resolve().parent.parent.joinpath('README.md').read_text()
ids = Tokenizer().encode(text + '\n' + rows)
assert len(ids) > 1024
Path('ids.txt').write_text(' '.join(map(str, ids)))
