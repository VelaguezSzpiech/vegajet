# SPDX-License-Identifier: AGPL-3.0-only
"""Generate extra proof TUs only; leave both the engine and upstream tests intact."""
from pathlib import Path


def extend(name, edits):
    text = Path(f'tests/test_hy41_{name}.cpp').read_text()
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f'{name}: unexpected fixture layout: {old}')
        text = text.replace(old, new)
    Path(f'../extra_{name}.cpp').write_text(text)


extend('direct_plan', [('655359u,655360u,980144u', '655359u,655360u,655361u,980144u')])
extend('far_refine', [
    ('run(vj_hy41_far_screen_rows,a,', '''// Save the unscreened query state, including junk scratch and zeroed histograms.
        alignas(256) static float control[4][scan_tmp(kCacheTiles)];
        memcpy(control, tmp, sizeof tmp);
        run(vj_hy41_far_screen_rows,a,'''),
    ('assert(!sync[kIStatus]);', '''assert(!sync[kIStatus]);
            uint32_t count;
            memcpy(&count, tmp[r]+kXP+kPT, sizeof count);
            assert(count >= kPick && count <= p.n);
            alignas(16) decltype(out) expected;
            memset(expected,0xa5,sizeof expected);
            memset(sync,0,sizeof sync);
            auto base = s;
            base.tmp = uint64_t(control[r]); base.screen = a.screen;
            base.list = uint64_t(expected[0]);
            base.tx[0] = uint64_t(expected[1]); base.tx[1] = uint64_t(expected[2]);
            run(vj_hy41_stripe_scan,base,kIGroups);
            assert(!sync[kIStatus]);
            assert(!memcmp(&count,control[r]+kXP+kPT,sizeof count));
            assert(!memcmp(out,expected,sizeof out));
            printf("pos=%u rank=%u row=%u refined=%u/%u tied=%d\\n",pos,card,r,count,p.n,tied && !r);'''),
    ('exercise(65535,4,0,true);', '''for (uint32_t pos : {655359u,655360u,655361u,980144u})
        for (uint32_t rank = 0; rank < 3; ++rank)
            exercise(pos,4,rank,false);
    exercise(655360,4,2,true);
    exercise(65535,4,0,true);'''),
])
