#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Install the exact-boundary experiment in an authenticated, disposable native tree."""
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent


def once(text,old,new):
    if text.count(old)!=1:
        raise ValueError("ambiguous native insertion: "+old[:100])
    return text.replace(old,new)


def span(text,start,end,new):
    if text.count(start)!=1 or text.count(end)!=1:
        raise ValueError("ambiguous native span: "+start[:90])
    a=text.index(start)
    b=text.index(end,a)
    return text[:a]+new+text[b:]


def install(src):
    shutil.copyfile(HERE/"shape.hpp",src/"core/hy41_replay.hpp")
    include='#include "core/hy41_replay.hpp"\n'
    prefix=src/"core/hy41_prefix.hpp"
    body=prefix.read_text()
    body=once(body,'#include "core/hy41_far.hpp"\n','#include "core/hy41_far.hpp"\n'+include)
    body=once(body,"static uint32_t rows(size_t tokens) {","static uint32_t rows(size_t tokens, uint32_t width = 64u) {")
    body=once(body,"(uint32_t(tokens) - 1u) & ~63u","replay::cut(uint32_t(tokens),width)")
    body=once(body,"uint64_t bytes, Read read) {\n        const uint32_t n = rows(ids.size());",
              """uint64_t bytes, Read read,
                                   uint32_t width = 64u, Entry* staging = nullptr) {
        const uint32_t n = rows(ids.size(),width);""")
    body=once(body,"fresh.checksum = fresh.hash(); fresh.stamp = ++clock;",
              """fresh.checksum = fresh.hash();
        if (staging) { *staging=std::move(fresh); return true; }
        return publish(std::move(fresh));
    }
    bool publish(Entry&& fresh) {
        if (fresh.session.empty() || fresh.tokens.empty() || fresh.bytes.empty()) return false;
        fresh.stamp = ++clock;""")
    body=once(body,"e.session == session && e.tokens == fresh.tokens",
              "e.session == fresh.session && e.tokens == fresh.tokens")
    prefix.write_text(body)

    prompt=src/"tools/hy41_prompt.cpp"
    body=prompt.read_text()
    body=once(body,'#include "core/heat_frame.hpp"\n','#include "core/heat_frame.hpp"\n'+include)
    body=once(body,"const uint32_t batch = N == 128u && real <= 64u ? 64u : N;",
              "const uint32_t batch = replay::batch_rows(N, real);")
    body=once(body,"const uint32_t first_batch = from / p.N,",
              """const replay::Schedule exact(n,p.N,from,p.h.context);
    if (exact.count != batches) p.stop("prefix replay: batch count");
    const uint32_t first_batch = exact.first,""")
    body=once(body,"return std::min(n, (i + 1u) * p.N) - std::max(from, i * p.N);",
              "return exact.tile(i).real;")
    body=once(body,"const uint32_t s = i & 1u, o = s ^ 1u; const bool more = i + 1u < batches;",
              """const auto replay_tile = exact.tile(i);
        const uint32_t s = replay_tile.buffer, o = s ^ 1u; const bool more = replay_tile.more;""")
    body=once(body,"!progress(std::min(n, (i + 1u) * p.N), us(t1, Clock::now()) / 1e3)",
              "!progress(replay_tile.begin + replay_tile.real, us(t1, Clock::now()) / 1e3)")
    # The original from==0 branch initializes the entire near prefix. On a
    # hit, keep completed rows and clear the unowned part to the same values.
    anchor="    // far_pack preserves unused columns"
    body=once(body,anchor,"""    if (from && from<near) for (uint32_t c=0;c<kCards;++c)
        for (uint32_t l=0;l<kLayers;++l) if (is_sparse(l)) {
            p.fill0(c,p.b[c].sparse[l]+uint64_t(from)*kCacheRowBytes,uint64_t(near-from)*kCacheRowBytes);
            p.fill0(c,p.b[c].keys[l]+uint64_t(from/kPool)*kIdxDim*kIndexKeyBytes,
                    uint64_t((near-from)/kPool)*kIdxDim*kIndexKeyBytes);
        }
"""+anchor)
    prompt.write_text(body)

    rows=src/"tools/hy41_engine_rows.inc"
    body=rows.read_text()
    body=once(body,"        static std::vector<uint8_t> kept[kCards]; std::vector<std::thread> t; std::string bad[kCards]; ",
              "        ")
    body=once(body,"    const auto rings = [&](bool save) {",
              "    static std::vector<uint8_t> replay_image[kCards];\n"
              "    const auto rings = [&](bool save) { auto& kept=replay_image;")
    # Do not let a failed or cancelled GEN publish an image. Only the exact
    # boundary is eligible. The usual held vector can also contain decode IDs.
    body=span(body,"    std::string source = \"miss\";","    diagnostic::Trace trace_v2",r'''    std::string source = "miss";
    if (serve.on() && (!replay::eligible(prompt_way,prompt_rows) || !diagnostic::reset_padding() ||
                       layers!=kLayers || !far_ctx))
        die("prefix replay needs an intact native reader and corrected packed padding");
    const replay::Plan replay_plan(uint32_t(cs.tokens.size()),prompt_way,prompt_rows,prompt_limit,
                                   serve.on() && !ask.fresh && !ask.session.empty());
    replay::Transaction replay_tx(replay_plan);
    PrefixRam::Entry replay_pending;
    bool replay_cancelled=false;
    const auto replay_stop = [&] {
        replay_cancelled = replay_cancelled || vj_quiesce_requested() || serve.cancelled();
        return replay_cancelled;
    };
    const auto replay_capture = [&](uint32_t n) {
        // This runs between native batches, after all three status checks.
        // Never reconstruct the ring by truncating a later generation.
        for (uint32_t c=0;c<kCards;++c) finish(c);
        rings(true);
        replay_tx.captured(n);
        if (ram && !reused && n==PrefixRam::rows(cs.tokens.size(),prompt_rows) && !replay_stop()) {
            const bool saved=prefix_ram.save(ask.session,cs.tokens,prefix_size(n),[&](auto& data) {
                bool ok=true;
                prefix_spans(n,[&](uint32_t c,uint64_t va,uint64_t at,uint64_t bytes) {
                    if (!ok) return;
                    cool(false);
                    if (replay_stop()) { ok=false; return; }
                    if (const auto* mirror=replay::mirrored(replay_image[c],row_set[c][0].b,va,bytes))
                        std::memcpy(data.data()+at,mirror,bytes);
                    else if (!download(c,data.data()+at,va,bytes)) die("prefix download");
                });
                return ok;
            },prompt_rows,&replay_pending);
            if (!saved && !replay_cancelled)
                std::printf("PREFIX %s: no RAM checkpoint at %u rows\n",ask.id.c_str(),n);
        }
    };
    if (serve.on()) {
        serve.begin(ask); hy41_heat::check();
        pos=reused=replay_plan.snapshot(cs.tokens,serve.held,serve.snap);
        serve.snap=0;
        const auto* e=ram && replay_plan.enabled ?
            prefix_ram.find(ask.session,cs.tokens,prefix_size,pos) : nullptr;
        if (e) {
            pos=reused=uint32_t(e->tokens.size());
            if (!replay_plan.valid_cut(pos)) die("prefix replay: incompatible RAM image");
            source="ram";
            for (uint32_t c=0;c<kCards;++c) finish(c);
            if (pos==replay_plan.boundary)
                for (auto& image:replay_image) image.resize(replay::ring_bytes);
            prefix_spans(pos,[&](uint32_t c,uint64_t va,uint64_t at,uint64_t bytes) {
                cool(false);
                if (replay_stop()) return;
                if (!upload(c,va,0,e->bytes.data()+at,bytes)) die("prefix upload");
                if (pos==replay_plan.boundary)
                    if (auto* mirror=replay::mirrored(replay_image[c],row_set[c][0].b,va,bytes))
                        std::memcpy(mirror,e->bytes.data()+at,bytes);
            });
        } else if (pos) {
            source="snapshot";
            rings(false);
        }
        replay_tx.select(pos,source=="snapshot");
        if (!replay_stop() && replay_tx.capture_restored()) replay_tx.captured(pos);
        if (replay_stop()) {
            serve.held.clear(); serve.say("END "+ask.id+" cancelled 0 0 0 0"); continue;
        }
        serve.held.assign(cs.tokens.begin(),cs.tokens.begin()+pos);
    }
''')
    body=once(body,"serve.on() ? cs.tokens.size() - pos >= prompt_limit :",
              "serve.on() ? replay_plan.reader :")
    body=once(body,"prompt.read(text, pt, reused & ~63u,",
              "prompt.read(text, pt, reused,")
    body=once(body,"cool(false); if (!serve.cancelled()) return true; pos = n; return false;",
              """cool(false);
            if (!replay_stop() && replay_tx.progress(n)) replay_capture(n);
            if (!replay_stop()) return true;
            pos=n;
            return false;""")
    body=once(body,"if (best == UINT32_MAX) { serve.held.assign(",
              "if (best == UINT32_MAX || replay_cancelled) { serve.held.assign(")
    body=span(body,"        const auto s0 = Clock::now(); rings(true); serve.snap = pos;",
              '        serve.say("START "',
              '''        std::printf("SERVE %s: %zu tokens, %u kept, exact reader checkpoint %u, source %s\\n",
                    ask.id.c_str(),cs.tokens.size(),reused,replay_plan.boundary,source.c_str());
''')
    anchor="        serve.held.assign(tokens.begin(), tokens.begin() + pos); char l[96];"
    body=once(body,anchor,r'''        const bool replay_complete=!replay_cancelled && (halt || pos>=last_pos);
        serve.snap=replay_tx.finish(replay_complete);
        if (serve.snap && !replay_pending.tokens.empty()) {
            if (replay_pending.tokens.size()!=serve.snap || !prefix_ram.publish(std::move(replay_pending)))
                die("prefix replay: checkpoint commit");
            std::printf("PREFIX %s: saved %u rows after complete request\n",ask.id.c_str(),serve.snap);
        }
'''+anchor)
    rows.write_text(body)
    return ["core/hy41_replay.hpp","core/hy41_prefix.hpp","tools/hy41_engine_rows.inc","tools/hy41_prompt.cpp"]
