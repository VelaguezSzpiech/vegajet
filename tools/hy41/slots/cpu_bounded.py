#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate a CPU-only parser/room probe. No KFD device or launch code is linked."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    engine = (args.source / 'tools/hy41_engine.cpp').read_text()
    prompt = (args.source / 'tools/hy41_prompt.cpp').read_text()
    # Extract the real CLI and room code verbatim. Keep only the CPU planner
    # and direct metadata reads, never any device setup, loaders or inference.
    cpu = engine[:engine.index('static kfd::Device* g_dev')]
    cpu += '[[noreturn]] static void die(const std::string& m) { std::fprintf(stderr, "CPU REJECT %s\\n", m.c_str()); std::exit(1); }\n'
    cpu += engine[engine.index('struct Case {'):engine.index('int main(int argc,')]
    cpu += 'int main(int argc, char** argv) {\n'
    cpu += engine[engine.index('    std::string model, table, mod,'):engine.index('    kfd::Device dev;')]
    cpu += ('    if (!raw_batch || !prompt_room || !raw_capacity) die("missing raw room");\n'
            '    for (uint32_t c=0;c<kCards;++c) std::printf("CPU rank=%u sum=%llu expected=%llu\\n", c, '
            '(unsigned long long)prompt_room->sum(c), (unsigned long long)slots::expected_taken(c));\n'
            '    return 0;\n}\n')
    assert all(f not in cpu for f in ('prepare_compute(', 'kfd::Device ', 'activate_compute', 'load_hsaco'))
    # Prompt::plan uses global way selectors in the pinned prefill source.
    # Function-sections and --gc-sections retain only CPU planner dependencies.
    planner = prompt[:prompt.index('struct Prompt::Impl')]
    prefill = (args.source / 'tools/hy41_prefill_engine.cpp').read_text()
    ways = prefill[:prefill.index('static kfd::Device* g_dev')]
    ways += cpu[cpu.index('[[noreturn]] static void die'):cpu.index('struct Case {')]
    ways += prefill[prefill.index('struct CaseSpec {'):prefill.index('static uint32_t partners(')]
    planner = planner.replace('#include "tools/hy41_prefill_engine.cpp"', '#include "cpu_ways.inc"')
    with (args.out / 'cpu_ways.inc').open('x') as out:
        out.write(ways)
    planner += prompt[prompt.index('static bool wide_routers('):prompt.index('void Prompt::open(')]
    planner += '} // namespace vegajet::hy41\n'
    for name, body in [('cpu_room.cpp', cpu), ('cpu_prompt.cpp', planner)]:
        with (args.out / name).open('x') as out:
            out.write(body)


if __name__ == '__main__':
    main()
