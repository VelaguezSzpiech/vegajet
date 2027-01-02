#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Produce a reversible patch from an authenticated sealed-stripes-v4-p1 tree.

No in-place application. build.sh copies the parent and verifies both directions.
"""
import difflib
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SLOTS = 'tools/hy41/slots/'
NATIVE = SLOTS + 'native_batch.hpp'
BOUNDED = SLOTS + 'bounded.hpp'
STREAM = SLOTS + 'stream.hpp'
GUARD = 'core/hy41_synth_guard.hpp'
ENGINE = 'tools/hy41_engine.cpp'
ROWS = 'tools/hy41_engine_rows.inc'
BASE = (NATIVE, BOUNDED, GUARD, ENGINE, ROWS)
STREAM_SHA = {
    'stream.hpp': '5ada22ff5ca9c380c14b1a43292fa66bd93f6898e2eac893c604af8620cc919d',
    'stream_state.hpp': '65dd64c2aba70942d5801a1239383effe72b4d02d4e7a46bcd59ae2038198b51',
    'stream_wire.hpp': '63a948ef9a8c2c0fde6bd44ae94ba0b67ba7f1659b4ee578426d6c82d9b7093a',
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def emit(base):
    manifest = base / 'candidate.sha256'
    require(hashlib.sha256(manifest.read_bytes()).hexdigest() ==
            '1b8ae95106dbf2d2526506e9f275e34e3332338205998f908f67253cda039d10', 'wrong native parent')
    pins = dict(line.split('  ', 1)[::-1] for line in manifest.read_text().splitlines())
    src = base / 'source'
    for name in BASE:
        require(hashlib.sha256((src / name).read_bytes()).hexdigest() == pins[name], name)
    original = {name: (src / name).read_text() for name in BASE}
    new = original.copy()
    for name, sha in STREAM_SHA.items():
        path = HERE.parent / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, name)
        new[SLOTS + name] = path.read_text()
    for name in ('stream_cache.hpp', 'stream_service.hpp', 'native_serve.inc'):
        new[SLOTS + 'serve/' + name] = (HERE / name).read_text()

    def change(file, old, updated):
        require(new[file].count(old) == 1, (file, old))
        new[file] = new[file].replace(old, updated)

    change(STREAM, 'if (!q.id || q.id<=last_)',
           'if (q.id>=1000000000000ull || q.id!=(last_ ? last_+1u : 100000000000ull))')
    change(STREAM, 'if (!id || id>last_)', 'if (id<100000000000ull || id>last_)')
    change(STREAM, 'if (q.first != q.tokens.size()',
           '''if (q.first>context-4096u ||
            (q.budget!=12 && q.budget!=24 && q.budget!=512 && q.budget!=4096) ||
            q.stop.size()!=2 || q.stop[0]!=120025 || q.stop[1]!=120000 ||
            q.first != q.tokens.size()''')
    change(STREAM, '    Lease next() {', '''    void cancel_all() {
        while (!waiting_.empty()) cancel(waiting_.front().id);
        for (auto& s:slots_) if (s.req) s.req->cancelled=true;
    }
    void check_destination(const Lease& action,uint32_t s) const {
        if (poison_ || action!=lease_ || action.count!=1 || s>=capacity_ ||
            ticket(action.rows[0].slot)!=action.rows[0])
            throw std::logic_error("stale private cache transaction");
        if (action.task==Task::transfer && s && action.target==s && !occupied(s) &&
            action.rows[0].slot==0) return;
        if (action.task==Task::prefill && action.target==action.rows[0].slot &&
            (s==action.target || (!s && !occupied(s))) && !request(action.target).made()) return;
        throw std::logic_error("non-vacant private destination");
    }

    Lease next() {''')
    change(NATIVE, '    const NativeState layout;', '''    const NativeState layout;
private:
    uint32_t capacity_=0;
public:
    uint32_t capacity() const { return capacity_; }
    // A serving arena owns physical homes, never fictitious batch cases.
    RawBatch(uint32_t count,uint32_t context,uint32_t format):
            reserve_(0),layout(context),capacity_(count) {
        if ((count!=2 && count!=4) || count>std::min(kSiteRowsMax,far::kRowsMax) ||
            context!=262144 || format!=far::kFar8)
            throw std::invalid_argument("invalid serving arena");
    }''')
    change(NATIVE, 'reserve_(0), layout(context) {', 'reserve_(0), layout(context), capacity_(count) {')
    change(NATIVE, 'return rows_.front().first > kTopPositions;', 'return !rows_.empty() && rows_.front().first > kTopPositions;')
    change(NATIVE, 'layout.bytes() * (width() - 1u)', 'layout.bytes() * (capacity() - 1u)')
    change(NATIVE, '        if (!prefill() || !m || m >= width() || round_ || card >= kCards ||',
           '''        if (!prefill() || !m || m>=width() || round_)
            throw std::invalid_argument("unexpected private prefill copy");
        snapshot_rows(m,card,rows_[m].first,src,far_src,dst,far_dst,copy);
    }
    template<typename Copy>
    void snapshot_rows(uint32_t m,uint32_t card,uint32_t rows,
                       const StepBuffers& src,const far::Buffers& far_src,
                       const StepBuffers& dst,const far::Buffers& far_dst,Copy copy) const {
        if (!m || m>=capacity() || card>=kCards || rows<=kTopPositions || rows>layout.context() ||''')
    change(NATIVE, '        const auto rows = rows_[m].first;\n', '')
    change(BOUNDED, 'bool striped = false)', 'bool striped = false, bool serving = false)')
    change(BOUNDED, 'cases.size() != width ||',
           '''(serving ? !cases.empty() : cases.size() != width) ||
        (serving && (std::getenv("VJ_HY41_FAR_ONE") || std::getenv("VJ_HY41_EARLY_CHECK"))) ||''')
    change(GUARD, '    bool bind_prefold(', '''    // Mapped zero fill only follows the frozen owner's complete clear plan.
    // Keep ordinary dispatch and packed_copy closed to this operation.
    void packed_zero(unsigned c,uint32_t gx,const CopyKA& a) const {
        need(!a.src && a.words && a.words<=(4ull<<20)/4 && gx==(a.words+255)/256);
        extent(c,a.dst,a.words*4,true,true);
    }
    bool bind_prefold(''')
    change(ENGINE, '#include "tools/hy41/slots/striped.hpp"', '''#include "tools/hy41/slots/striped.hpp"
#include "tools/hy41/slots/serve/stream_cache.hpp"
#include "tools/hy41/slots/serve/stream_service.hpp"''')
    change(ENGINE, '    uint32_t raw_width = 0;', '''    uint32_t raw_width = 0;
    std::unique_ptr<slots::SlotOwner> slot_owner;
    std::optional<slots::StreamWire> slot_wire;''')
    change(ENGINE, '        if (a == "--independent-raw" || a == "--striped-raw") {',
           '''        if (slot_owner && a=="--case") die("private serving cannot consume --case");
        if (a=="--slot-width") {
            if (i!=1) die("--slot-width must be the first option");
            if (std::setvbuf(stdout,nullptr,_IOLBF,0) || std::signal(SIGPIPE,SIG_IGN)==SIG_ERR)
                die("private output setup failed");
            try {
                raw_width=slots::raw_width(next());
                slot_owner=std::make_unique<slots::SlotOwner>(raw_width);
                if (raw_width==4) stripe_store=std::make_unique<Stripes>();
            } catch (const std::exception& e) { die(e.what()); }
        }
        else if (a == "--independent-raw" || a == "--striped-raw") {''')
    change(ENGINE, 'else if (a == "--serve") { if (!serve.open(next())) die("--serve IN:OUT: two open pipes"); }',
           '''else if (a == "--serve") {
            if (slot_owner) {
                if (slot_wire) die("duplicate --serve");
                try { slot_wire.emplace(slots::StreamWire::pipes(next())); }
                catch (const std::exception& e) { die(e.what()); }
            } else if (!serve.open(next())) die("--serve IN:OUT: two open pipes");
        }''')
    change(ENGINE, 'if (cases.empty() && !serve.on()) die("no --case");',
           '''if (slot_owner && !slot_wire) die("--slot-width needs --serve IN:OUT");
    if (cases.empty() && !serve.on() && !slot_owner) die("no --case");''')
    change(ENGINE, 'check_bounds, cases, bool(stripe_store))',
           'check_bounds, cases, bool(stripe_store), bool(slot_owner))')
    change(ENGINE, 'try { raw_batch = std::make_unique<slots::RawBatch>(raw_width, context, cache_form, cases); }',
           '''try {
            if (slot_owner) raw_batch=std::make_unique<slots::RawBatch>(raw_width,context,cache_form);
            else raw_batch=std::make_unique<slots::RawBatch>(raw_width,context,cache_form,cases);
        }''')
    change(ENGINE, r'serving=0\n", raw_width, unsigned(!stripe_store));',
           r'serving=%u\n", raw_width, unsigned(!stripe_store), unsigned(bool(slot_owner)));')
    change(ENGINE, 'Case live; Serve::Request ask;', 'Case live{}; Serve::Request ask;')
    change(ENGINE, 'case_at = 0; serve.on() ?', 'case_at = 0; slot_owner ? case_at==0 : serve.on() ?')
    change(ENGINE, 'const Case& cs = serve.on() ?', 'const Case& cs = (slot_owner || serve.on()) ?')
    change(ROWS, 'return raw_batch ? raw_batch->pos(m) : pos + m;',
           'return slot_owner ? slot_owner->pos(m) : raw_batch ? raw_batch->pos(m) : pos + m;')
    change(ROWS, 'if (raw_batch) engram_ids(',
           '''if (slot_owner) engram_ids(loader.meta,toks[m],slot_owner->previous(m,1),slot_owner->previous(m,2),id);
                else if (raw_batch) engram_ids(''')
    change(ROWS, 'have || !raw_batch || k != Stripes::width || first',
           'have || !raw_batch || first || (slot_owner ? k!=slot_owner->width() : k!=Stripes::width)')
    change(ROWS, 'stripe_fences = stripe_store->route(*raw_batch, out_k,',
           '''const auto route_rows=[&](const auto& active) {
                    return stripe_store->route(active, out_k,''')
    change(ROWS, '                    return lists_k[c][cache_region(pos)][m].list.at(site);\n                });',
           '''                    return lists_k[c][cache_region(pos)][m].list.at(site);
                }); };
                stripe_fences=slot_owner ? route_rows(*slot_owner) : route_rows(*raw_batch);''')
    change(ROWS, 'look_us[k].push_back(us(w0, Clock::now()));',
           'if (!slot_owner) look_us[k].push_back(us(w0, Clock::now()));')
    change(ROWS, '} else if (passes) {', '} else if (passes && !slot_owner) {')
    change(ROWS, '#include "tools/hy41/slots/native_run.inc"', '''#include "tools/hy41/slots/serve/native_serve.inc"
#include "tools/hy41/slots/native_run.inc"''')
    for name, text in new.items():
        require(text.endswith('\n'), 'unterminated input '+name)
        if name not in original:
            require(not (src / name).exists(), 'file already present '+name)
        sys.stdout.writelines(difflib.unified_diff(
            original.get(name, '').splitlines(True), text.splitlines(True),
            fromfile='a/'+name if name in original else '/dev/null', tofile='b/'+name))


if __name__ == '__main__':
    emit(Path(sys.argv[1]))
