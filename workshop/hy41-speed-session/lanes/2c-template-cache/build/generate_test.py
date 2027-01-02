# Build a standalone C++ test with the engine's exact local lambdas, not a second cache implementation.
from pathlib import Path
here = Path(__file__).resolve().parent
tools = here.parent / 'source/tools'
rows = (tools / 'hy41_engine_rows.inc').read_text()
serve = (tools / 'hy41/slots/serve/native_serve.inc').read_text()
engine = (tools / 'hy41_engine.cpp').read_text()
def extract(text, start, end):
    assert text.count(start) == 1
    a = text.index(start)
    return text[a:text.index(end, a)].rstrip()
chunks = {
    'TYPE': extract(engine, '    struct CachedList {', '\n'),
    'CACHE': extract(rows, '#include "tools/hy41/slots/serve/list_cache.hpp"', '    static CachedList lists_k'),
    'BUILD': extract(rows, '    const auto build_now =', '    // @soon: launch 0'),
    'REBOUND': extract(serve, '            if (rebound) {', '            const auto inputs='),
}
text = (here / 'test_list_cache.cpp.in').read_text()
for key, chunk in chunks.items():
    assert text.count('//' + key + '@') == 1
    text = text.replace('//' + key + '@', chunk)
(here / 'test_list_cache.cpp').write_text(text)
