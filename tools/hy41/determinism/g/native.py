#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Merge the audited G codec into an isolated thermal + raw diagnostic build."""
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
G = Path(sys.argv[1]).resolve()/'spg/src'
ROOT = Path.cwd()
OUT = Path(sys.argv[2]).resolve()
if ROOT != OUT/'source' or (ROOT/'.git').exists():
    sys.exit('Only assemble in a private, fresh build source directory')


def once(body,old,new):
    if body.count(old)!=1:
        raise ValueError(f'host insertion point changed, refusing assembly: {old!r}')
    return body.replace(old,new)


def edit(file,replacements):
    path = ROOT/file
    body = path.read_text()
    for old,new in replacements:
        body = once(body,old,new)
    path.write_text(body)


def after(part):
    return lambda suffix:(part,part+suffix)


def between(body,a,b):
    if body.count(a)!=1 or body.count(b)!=1:
        raise ValueError('prototype insertion point changed')
    return body[body.index(a):body.index(b,body.index(a))]


for part in ('hy41_document.hpp','hy41_sessions.cpp','hy41_sessions.hpp'):
    dest = ROOT/'core'/part
    if dest.exists():
        raise ValueError(f'host already has {part}')
    shutil.copyfile(G/'core'/part,dest)
shutil.copyfile(HERE/'bridge.hpp',ROOT/'core/hy41_g_bridge.hpp')

# Carry over only the parser extension from G. Retain the guarded heat path,
# shutdown logic, wire framing and original non-session parsing.
prototype = (G/'core/hy41_serve.hpp').read_text()
wire = between(prototype,'            else if (!policy.rfind(" multi:", 0)) {',
               '#endif\n            else {')
wire = once(wire,'if (!valid(user) ||','if (user == group || !valid(user) ||')
edit('core/hy41_serve.hpp',[
    after('#include "core/heat_frame.hpp"')('\n#include <charconv>'),
    ('bool ram = false, fresh = false; };',
     'bool ram = false, fresh = false, multi = false; std::string group; uint32_t shared = 0, anchor = 0; };'),
    after('            if (policy == " off") { r.fresh = true; r.session = "!"; }\n')(wire)
])

edit('tools/hy41_engine.cpp',[
    after('#include "tools/hy41_determinism.hpp"')('\n#include "core/hy41_g_bridge.hpp"'),
    after('double arena = 0; float spec_conf = 0.7f; Serve serve;')('\n    GBridge session_bridge;'),
    ('        else if (a == "--case") {','''        else if (a == "--g-ram") {
            const auto slots = next(), mib = next(), identity = next();
            if (!session_bridge.configure(slots,mib,identity)) die("invalid or duplicate --g-ram");
        }
        else if (a == "--case") {'''),
    after('    if (cases.empty() && !serve.on()) die("no --case");')('''
    if (session_bridge.enabled()) {
        if (!serve.on() || !far_ctx || layers != kLayers || prompt_limit != 512 ||
            prompt_way != 31 || prompt_rows != 128 || !diagnostic::reset_padding())
            die("G checkpoints require live paired reader and corrected packed tail");
        try { session_bridge.open(context,cache_form); }
        catch (const std::exception& e) { die(e.what()); }
    }''')
])

# Both directions use the original checked upload / download lambdas, never
# direct VRAM accesses. Fences precede the very first card transfer. The
# capture hook runs before the next tile mutates the rings.
marker = '    std::string source = "miss";'
edit('tools/hy41_engine_rows.inc',[
    after(marker)('''
    const auto session_stop = [&] { return vj_quiesce_requested() || serve.cancelled(); };
    const auto session_capture = [&](uint32_t cut) {
        if (!ask.multi || !session_bridge.capture_at(ask,cut) || session_stop()) return;
        for (uint32_t c=0; c<kCards; ++c) finish(c);
        session_bridge.capture(ask,cut,[&](uint32_t c, Sessions::Span s, unsigned char* dst) {
            cool(false);
            if (session_stop()) return false;
            const auto va = Sessions::base(row_set[c][0],s);
            if (!va || !download(c,dst,va+s.offset,s.bytes)) die("session download");
            return true;
        },session_stop);
    };'''),
    after('        Serve::Keep how; pos = reused = Serve::reuse(cs.tokens, serve.held, serve.snap, how);')('''
        if (ask.multi) {
            if (!session_bridge.enabled()) {
                serve.say("END " + ask.id + " error 0 0 0 0"); continue;
            }
            if (pos || !ask.fresh || ask.ram) die("G legacy cache contamination");
            for (uint32_t c=0; c<kCards; ++c) finish(c);
            const auto hit = session_bridge.restore(ask,[&](uint32_t c, Sessions::Span s, Sessions::Bytes data) {
                cool(false);
                if (session_stop()) return false;
                const auto va = Sessions::base(row_set[c][0],s);
                if (!va || !upload(c,va,s.offset,data.data(),data.size())) die("session upload");
                return true;
            },session_stop);
            if (session_stop()) {
                serve.held.clear(); serve.snap=0;
                serve.say("END " + ask.id + " cancelled 0 0 0 0"); continue;
            }
            pos = reused = hit.rows; source = hit.source;
        }'''),
    ('        } else if (pos) {\n            if (how == Serve::Keep::snap)',
     '        } else if (pos && !ask.multi) {\n            if (how == Serve::Keep::snap)'),
    ('ask.fresh ? "off" : ask.ram ? "ram" : "live"',
     'ask.multi ? "multi" : ask.fresh ? "off" : ask.ram ? "ram" : "live"'),
    ('serve.on() ? cs.tokens.size() - pos >= prompt_limit',
     'serve.on() ? cs.tokens.size() - (ask.multi ? 0u : pos) >= prompt_limit'),
    ('cool(false); if (!serve.cancelled()) return true; pos = n; return false;',
     'cool(false); session_capture(n); if (!session_stop()) return true; pos = n; return false;')
])
engine = (ROOT/'tools/hy41_engine.cpp').read_text()
rows = (ROOT/'tools/hy41_engine_rows.inc').read_text()
if not all(t in engine for t in ('hy41_heat::watchdog','hy41_heat::check(); if (!copies.into',
                                 'hy41_heat::check(); if (!copies.span')):
    raise ValueError('missing checked transfer path')
if 'serve.begin(ask); hy41_heat::check();' not in rows:
    raise ValueError('missing TP3 boundary check')
compiler = (HERE.parents[1]/'compile_host.sh').read_text()
compiler = once(compiler,'for part in hsaco_gate grid_planner',
                'for part in hy41_sessions hsaco_gate grid_planner')
compiler = once(compiler,'{engine,prompt,hsaco_gate,','{engine,prompt,hy41_sessions,hsaco_gate,')
compiler = once(compiler,'-lpthread -ldl','-lpthread -ldl -lcrypto')
(OUT/'compile_g.sh').write_text(compiler)
