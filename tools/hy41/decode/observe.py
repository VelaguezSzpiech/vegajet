#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Instrument a disposable D01+D02 build for parity before timing the unchanged candidates."""
import hashlib
from pathlib import Path
import sys

def replace_once(text,before,after):
    if text.count(before)!=1:raise ValueError('unexpected host revision')
    return text.replace(before,after)

def instrument(s):
    decl='    static RowRing rows_ring;'
    s=replace_once(s,decl,r'''    // Per completed request. Count actual enqueues, not lists prepared speculatively.
    uint32_t d_lookup = 0, d_match = 0;
    struct DPass { uint32_t pos, available, width, accepted, copy, model, indexed, slots, proposals[3]; };
    std::vector<DPass> d_order;
    uint64_t d_screen[3]{}, d_refine[3]{}, d_rows[3]{};
    double d_scan_us = 0.0, d_index_us = 0.0;
    const auto d_enabled = [](const char* key) {
        const auto* val = std::getenv(key);
        return val && !std::strcmp(val, "1");
    };
    const bool d_index = d_enabled("VJ_HY41_COPY_INDEX");
    const bool d_deep = d_enabled("VJ_HY41_SCREEN_ROWS");
    static_assert(kCards == 3);
'''+decl)
    launch='                launch(c, q.x.kernel, q.x.gx, q.x.gy, q.x.block, q.x.ka, q.x.bytes, q.barrier);'
    s=replace_once(s,launch,launch+r'''
                if (!std::strcmp(q.x.kernel,"vj_hy41_far_screen_rows")) {
                    attn::ScreenRowsKA dc;
                    if (!d_deep || q.x.bytes != sizeof dc || !q.barrier) die("D02 unexpected screen ABI");
                    std::memcpy(&dc,q.x.ka,sizeof dc);
                    if (dc.rows < 1u || dc.rows > 4u) die("D02 invalid query count");
                    ++d_screen[c]; d_rows[c] += dc.rows;
                }
                if (!std::strcmp(q.x.kernel,"vj_hy41_far_refine")) ++d_refine[c];''')
    old='''            if (A.copy && k > 1u && (!serve.on() || ask.drafts))
                match = index_copy ? copy_index.lookup(tokens, k - 1u, copied) : copy_drafts(tokens, k - 1u, copied);'''
    s=replace_once(s,old,r'''            if (A.copy && k > 1u && (!serve.on() || ask.drafts)) {
                if (index_copy) {
                    const auto begin_idx = Clock::now();
                    match = copy_index.lookup(tokens,k - 1u,copied);
                    const auto begin_scan = Clock::now();
                    uint32_t expected[kSpecRows]{};
                    uint32_t reference = copy_drafts(tokens,k - 1u,expected);
                    d_scan_us += us(begin_scan,Clock::now());
                    d_index_us += us(begin_idx,begin_scan);
                    if (match != reference || (match && !std::equal(copied,copied+k-1u,expected)))
                        die("D01 proposal drift");
                    ++d_lookup; d_match += match != 0;
                } else match = copy_drafts(tokens,k-1u,copied);
            }''')
    anchor='        uint32_t k = most(pos, std::min(A.k, last_pos - pos));'
    s=replace_once(s,anchor,anchor+r'''
        const uint32_t d_at=pos, d_available=k, d_previous=d_lookup;
        uint32_t d_slots=0;
        bool d_model=false;''')
    anchor='                run_draft(pos, tokens[pos], q, hidden_row,'
    s=replace_once(s,anchor,'                d_model=true;\n'+anchor)
    anchor='                if (drafter.sw.skip) ++slots_run[draft::draft_slots_needed(q.conf, n, limit)];'
    s=replace_once(s,anchor,r'''                if (!drafter.sw.skip || n != 3u) die("D audit requires three-slot DFly");
                d_slots=draft::draft_slots_needed(q.conf, n, limit);
                ++slots_run[d_slots];''')
    anchor='        if (copy_round) copy_taken += hidden_row, copy_round = false;'
    s=replace_once(s,anchor,r'''        if (k<1u || k>4u || toks.size()!=k) die("D proposal count");
        d_order.push_back({d_at,d_available,k,unsigned(hidden_row),
                           unsigned(copy_round),unsigned(d_model),d_lookup-d_previous,d_slots,
                           {k>1u?toks[1]:0u,k>2u?toks[2]:0u,k>3u?toks[3]:0u}});
'''+anchor)
    end='        if (!trace_v2.end(made.size(),'
    s=replace_once(s,end,r'''        for (uint32_t c=0; c<kCards; ++c) {
            if (d_screen[c]!=d_screen[0] || d_refine[c]!=d_rows[c] || d_rows[c]!=d_rows[0])
                die("D02 asymmetric dispatch or incomplete refinement");
        }
        if (d_match != (index_copy ? copy_rounds : 0u)) die("D01 copy count drift");
        if (d_order.size()!=rounds) die("D pass coverage");
        for (const auto& step : d_order)
            if (std::printf("HY41ROUND case=%s at=%u available=%u width=%u taken=%u copy=%u model=%u indexed=%u slots=%u proposals=%u,%u,%u\n",
                cs.name.c_str(),step.pos,step.available,step.width,step.accepted,step.copy,step.model,step.indexed,
                step.slots,step.proposals[0],step.proposals[1],step.proposals[2])<0)
                die("D pass observation failure");
        if (std::printf(
              "HY41DECODE case=%s index=%u deep=%u eligible=%u lookups=%u hits=%u screen_per_rank=%llu refine_per_rank=%llu index_us=%.3f scan_us=%.3f\n",
              cs.name.c_str(),unsigned(d_index),unsigned(d_deep),unsigned(index_copy),d_lookup,d_match,
              (unsigned long long)d_screen[0],(unsigned long long)d_refine[0],d_index_us,d_scan_us)<0 ||
              std::fflush(stdout)) die("D observation failure");
'''+end)
    return s

if __name__=='__main__':
    p=Path(sys.argv[1])
    if hashlib.sha256(p.read_bytes()).hexdigest()!='fe5efcd2c772f1de780979cc26785bce58cff249a291b633f23a55f25aa83185':
        raise ValueError('require the original combined candidate')
    p.write_text(instrument(p.read_text()))
