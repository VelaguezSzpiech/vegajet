# SPDX-License-Identifier: AGPL-3.0-only
"""Instrument the hash-pinned merged host at TP3 rendezvous boundaries."""
from pathlib import Path
import shutil

shutil.copyfile(Path(__file__).with_name('heat_frame.hpp'), 'core/heat_frame.hpp')


def patch(name, edits):
    path = Path(name)
    src = path.read_text()
    for before, after in edits:
        if src.count(before) != 1:
            raise RuntimeError(f'unexpected host layout in {name}: {before}')
        src = src.replace(before, after)
    path.write_text(src)


def gate(anchor):
    return anchor, anchor + ' hy41_heat::check();'


header = Path('core/hy41_serve.hpp').read_text()
line, = [l for l in header.splitlines() if 'static bool heat(' in l]
warm_line, = [l for l in header.splitlines() if 'static bool warm(' in l]
switch_line, = [l for l in header.splitlines() if 'static int switch_ms(' in l]
brake_struct, = [l for l in header.splitlines() if 'double up = 4, down = 1, most = 900' in l]
brake_fn, = [l for l in header.splitlines() if 'static double brake_ms()' in l]
ease_fn, = [l for l in header.splitlines() if 'static int ease_us()' in l]
patch('core/hy41_serve.hpp', [
    ('#pragma once', '#pragma once\n#include "core/heat_frame.hpp"'),
    (line, '    static bool heat(int& m, int& j) { hy41_heat::gate(m, j); return true; }\n    static bool heat3(int& m, int& j, int& vr) { hy41_heat::gate(m, j, vr); return true; }'),
    (warm_line, '    static bool warm(bool first) { int m, j; return heat(m, j) && m > (first ? 62 : 66); }'),
    (switch_line, '    static int switch_ms() { int m, j; return heat(m, j) ? 20 * std::max(0, m - 58) : 0; }'),
    (brake_struct, '        double up = 2, down = 2, most = 300, kick = 15; int chip = 84, memory = 69, vrmem = 135; double rest = 5;'),
    ('double step(double t, int m, int j) {', 'double step(double t, int m, int j, int vr = 0) {\n            const int vhot = vr > vrmem ? (vr - vrmem) * 2 : -1;'),
    ('const int hot = std::max(j - chip, m - memory);', 'const int hot = std::max({j - chip, m - memory, vhot});'),
    (brake_fn, '    static double brake_ms() { static Brake b; int m, j, vr; return heat3(m, j, vr) ? b.step(now_s(), m, j, vr) : 0.; }'),
    (ease_fn, '    static int ease_us() { static Brake b{.up = .2, .down = .2, .most = 15, .kick = 2, .chip = 85, .memory = 70, .vrmem = 135, .rest = 10}; int m, j, vr; return heat3(m, j, vr) ? int(1e3 * b.step(now_s(), m, j, vr)) : 0; }'),
])
patch('tools/hy41_engine.cpp', [
    ('int main(int argc, char** argv) {', 'int main(int argc, char** argv) { hy41_heat::check(); std::jthread heartbeat(hy41_heat::watchdog);'),
    ('if (!dev.prepare_compute(', 'hy41_heat::check(); if (!dev.prepare_compute('),
    ('if (!dev.activate_compute_ranks(', 'hy41_heat::check(); if (!dev.activate_compute_ranks('),
    ('if (!dev.load_hsaco(c, mod + "/" + m', 'if (hy41_heat::check(); !dev.load_hsaco(c, mod + "/" + m'),
    ('if (!dev.load_hsaco(c, mod + "/" + name', 'if (hy41_heat::check(); !dev.load_hsaco(c, mod + "/" + name'),
    ('if (!dev.pack_loaded_code(', 'if (hy41_heat::check(); !dev.pack_loaded_code('),
    ('    prompt.open({&dev,', '    hy41_heat::check(); prompt.open({&dev,'),
    gate('for (uint32_t step = 0; !A.k && (step + 1u < steps || step < cs.tokens.size()); ++step) {'),
    gate('const auto fill0 = [&](uint32_t c, uint64_t va, uint64_t bytes) {'),
    gate('const auto enqueue = [&](const Launch& q) {'),
    gate('if (any_beside) {\n            for (uint32_t l = 0; l < layers; ++l) if (is_sparse(l)) {'),
    gate('const auto upload = [&](uint32_t c, uint64_t base, uint64_t off, const void* src, uint64_t n) {'),
    gate('const auto download = [&](uint32_t c, void* dst, uint64_t src, uint64_t n) {'),
    gate('sink.upload = [&](uint32_t c, uint64_t dst, const void* src, uint64_t bytes) {'),
    gate('back.upload = [&](uint32_t c, uint64_t dst, const void* src, uint64_t n) {'),
    gate('const auto run_draft = [&](uint32_t a, uint32_t bonus, Drafted& o, uint32_t row = 0, const std::function<void()>& beside_it = {}) {'),
])
patch('tools/hy41_engine_rows.inc', [
    gate('const auto pass = [&](uint32_t pos, const std::vector<uint32_t>& toks, bool made_here, Row* res) {'),
    gate('serve.begin(ask);'),
    gate('if (serve.on()) prompt.breathe = [&](uint32_t parts) {'),
    ('owed += (prompt_rows / 64u) * Serve::brake_ms() / std::max(1u, parts - 1u);', 'owed += Serve::brake_ms() / std::max(1u, parts - 1u);'),
    gate('while (pos < last_pos && !halt) {'),
])
patch('tools/hy41_prompt.cpp', [
    ('#include "tools/hy41_prompt.hpp"', '#include "tools/hy41_prompt.hpp"\n#include "core/heat_frame.hpp"'),
    gate('if (settle) settle(!at);'),
    gate('void go(Clock::time_point* submitted = nullptr) const {'),
    gate('void up(uint32_t c, uint64_t va, const void* src, uint64_t n) const {'),
    gate('void down(uint32_t c, void* dst, uint64_t va, uint64_t n) const {'),
    gate('void fill0(uint32_t c, uint64_t va, uint64_t bytes) const {'),
    gate('for (uint32_t i = first_batch; i < batches; ++i) {'),
])
