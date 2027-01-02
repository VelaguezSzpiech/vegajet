#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compose a reversible native mixed reader on one reviewed private source."""
import difflib
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SLOTS = Path('tools/hy41/slots')
OWNER = SLOTS/'stream.hpp'
LOOP = SLOTS/'serve/native_serve.inc'
PARENT = {
    'source.sha256': '0d294ab2ca61d86f2cca815e9548cb89b82d683ce1307774cd8df9c53b6904a8',
    'verified.sha256': '86c381568a9e0b7b19f3a921df5ad0e32530fe96f241aac95c8b3abc82b53a1d',
    'source/tools/hy41_prompt.cpp': 'fbce4b4d23c2e1edb97318cebc35bdb179862885ef5b1d94b2dc73b8943cb86e',
    'source/tools/hy41_engine.cpp': '2ff71cc50e51bcc1dece55aabfb99b15ae3ddb8e6b33f7c9c25f1e0b3a99d01c',
    Path('source')/OWNER: '584b6cc83ca89cc025b7e79864a2684251a86bb11f147bfb6381e6989e36269e',
    Path('source')/LOOP: '33ad00599ccc6c6f71cdd0840eac9f9ab2e428df250f310ccdee51a0846d5bb4',
}
DRIVER = 'c2175745068a8720ee2ad84431f2af80d33e2a759f36c30a6dce2e38b2cdc8de'


def once(body, old, new):
    if body.count(old) != 1:
        raise ValueError(f'non-unique source anchor {old[:80]}')
    return body.replace(old, new)


def owner(body):
    body = once(body, '    Lease lease_;', '''    Lease lease_;
    std::optional<Lease> reader_;
    uint32_t last_cut_=0, at_cut_=0;''')
    body = once(body, '                begin(Task::prefill);',
                '                begin(Task::prefill);\n                last_cut_=at_cut_=0;')
    body = once(body, '    Lease next() {', (HERE/'owner.inc').read_text() + '\n    Lease next() {')
    return once(body, '''        yield_=false;
        lease_={};''', '''        yield_=false;
        if (reader_) {
            lease_=*reader_;
            reader_.reset();
            check(lease_,Task::prefill);
        } else lease_={};''')


def loop(body):
    begin = body.index('            const auto begin_ns=slots::stream_now();')
    end = body.index('            cache.restore();', begin) + len('            cache.restore();')
    decoder = body[begin:end]
    body = once(body, decoder, '            decode(action);')
    body = once(body, '        bool read_once=false;',
                '        const auto decode=[&](const slots::Lease& action) {\n' +
                decoder + '\n        };\n        bool read_once=false;')
    begin = body.index('                    const auto best=prompt.read(')
    end = body.index('                    if (best==UINT32_MAX && q.cancelled)', begin)
    return once(body, body[begin:end], (HERE/'reader.inc').read_text())


def fixture(body):
    # Test-only implementation of the original Prompt::read resume contract.
    # Per-tile identity checks prevent dropped, reordered or duplicate inputs.
    body = once(body, '    OrderCheck order;', '''    OrderCheck order;
    uint32_t frontier=0, size=0;
    const uint32_t* original=nullptr;
    uint64_t rolling=0, resumes=0, reads=0;
    bool partial=false;''')
    body = once(body, '        assert(!from && !order.loading);', '''        assert(!order.loading && from%128==0 && from<ids.size());
        if (!from) {
            frontier=0;
            original=ids.data();
            size=uint32_t(ids.size());
            rolling=0;
        } else {
            assert(partial && from==frontier && original==ids.data() && size==ids.size());
            ++resumes;
        }
        ++reads;
        partial=false;''')
    body = once(body, '        for (uint32_t i=0;i<n;i+=128) {',
                '''        for (uint32_t i=from;i<n;i+=128) {
            assert(i==frontier);
            for (;frontier<std::min(n,i+128);++frontier)
                rolling=rolling*16777619u+ids.at(frontier);''')
    body = once(body, '                return UINT32_MAX;', '''                partial=true;
                return UINT32_MAX;''')
    body = once(body, '        return result(ids.back(),n-1u,t.rank_v,t.rank_id);',
                '''        uint64_t whole=0;
        for (const auto token:ids) whole=whole*16777619u+token;
        assert(rolling==whole && frontier==n);
        return result(ids.back(),n-1u,t.rank_v,t.rank_id);''')
    body = once(body, '            current[m]=owner.ticket(s);', '''            current[m]=owner.ticket(s);
            if (owner.reader_target()!=4) {
                assert(prompt.partial && s && s!=owner.reader_target());
                assert(owner.request(owner.reader_target()).tokens.data()==prompt.original);
            }''')
    body = once(body, '    std::fprintf(stderr,"CPU_FIXTURE zero_checked=', r'''    std::fprintf(stderr,"CPU_SEGMENTS reads=%llu resumes=%llu\n",
                 (unsigned long long)prompt.reads,(unsigned long long)prompt.resumes);
    std::fprintf(stderr,"CPU_FIXTURE zero_checked=''')
    return body


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compose(p):
    for name, digest in PARENT.items():
        if sha(p/name) != digest:
            raise ValueError(f'wrong native source {name}')
    for file, apply in ((OWNER, owner), (LOOP, loop)):
        before = (p/'source'/file).read_text()
        after = apply(before)
        print(''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                           'a/'+str(file), 'b/'+str(file))), end='')
    src = HERE.parent/'test_driver.cpp'
    if sha(src) != DRIVER:
        raise ValueError('unexpected fixture')
    with Path('test_driver.cpp').open('x') as out:
        out.write(fixture(src.read_text()))


if __name__ == '__main__':
    compose(Path(sys.argv[1]))
