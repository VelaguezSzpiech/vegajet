# SPDX-License-Identifier: AGPL-3.0-only
"""CPU replay of the actual HC wait calls with a missing peer and a fake clock."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

KERNELS = Path(__file__).resolve().parents[1] / 'ops' / 'kernels'
CXX = sys.argv[1] if __name__ == '__main__' and len(sys.argv) == 2 else os.getenv('CXX', 'c++')


def preprocess(name, *flags):
    # Select the actual legacy/mega branches without requiring HIP headers.
    src = (KERNELS / name).read_text()
    src = re.sub(r'^#(?:include|pragma once).*$', '', src, flags=re.M)
    return subprocess.check_output([CXX, '-E', '-P', '-x', 'c++', '-D__HIP_DEVICE_COMPILE__', *flags, '-'],
                                   input=src, text=True)


def main():
    bar = preprocess('vj_bar0_direct_push.hiph')

    def device_template(name):
        start = bar.rindex('template', 0, bar.index(f'bool {name}('))
        return bar[start:bar.index('\n}', start) + 2]

    # Stub only the device primitives. A flag that never arrives must cost one
    # full timeout, then at most one sticky-poll period per subsequent call.
    stub = '''
#include <cstdint>
#define VJ_B0_DEV inline
namespace vegajet::vmar {
unsigned ticks;
constexpr unsigned kPeerFlagU32Stride = 1024;
unsigned ar_clock() { return ticks++; }
void ar_pause() {}
bool ar_spin_abort(const unsigned* p, unsigned i) { return i % 64 == 63 && p && (*p & 2); }
}
namespace vegajet::bar0 {
constexpr unsigned kTimeoutTicks = 4096, kFlagTiles = 64;
struct ArTileDesc { unsigned epoch = 5, n = 3, flag = 0; };
bool tiles_alias_free(const ArTileDesc&) { return true; }
unsigned flag, word;
template<bool> unsigned load_poll_word(uint64_t addr) {
    return addr == reinterpret_cast<uint64_t>(&word) ? word : flag;
}
bool epoch_reached(unsigned f, unsigned e) { return int32_t(f - e) >= 0; }
bool reported;
template<bool> void note_wait_failure(unsigned* p, unsigned, unsigned) { if (p) reported = true; }
void __threadfence_system() {}
''' + device_template('spin_abort') + '\n' + device_template('leader_wait') + '''
}
template<class T> T* vjg(uint64_t va) { return reinterpret_cast<T*>(va); }
'''
    cases = [('boundary_fused', []), ('boundary_fused', ['-DVJ_HC_BOUNDARY_MEGA']), ('post_ar_fused', [])]
    with tempfile.TemporaryDirectory() as tmp:
        for name, flags in cases:
            src = preprocess(f'vj_ds41_hc_{name}.hip', *flags)
            call, = re.findall(r'vegajet::bar0::leader_wait[^;]+?\)(?=\s*[;?])', src, re.S)
            test = '''
int main() {
    using namespace vegajet;
    unsigned *status = &bar0::word, tile = 0, wg = 0;
    struct { uint64_t status; } a{reinterpret_cast<uint64_t>(status)};
    bar0::ArTileDesc ard;
    auto poll = [&] { return ''' + call + '''; };
    bar0::flag = ard.epoch + 1;
    if (!poll()) return 1;
    bar0::flag = ard.epoch - 1;
    if (poll() || vmar::ticks < bar0::kTimeoutTicks || bar0::reported) return 2;
    *status |= 2; // caller records timeout with atomicOr
    auto start = vmar::ticks;
    for (unsigned i = 1; i < 40; ++i) if (poll()) return 3;
    if (vmar::ticks - start > 39 * 65) return 4;
}
'''
            exe = Path(tmp) / 'poll'
            subprocess.run([CXX, '-std=c++17', '-x', 'c++', '-', '-o', exe], input=stub + test, text=True, check=True)
            result = subprocess.run([exe])
            if result.returncode:
                raise AssertionError(f'{name} {flags}: wait replay failed ({result.returncode})')
            if name == 'boundary_fused' and 'if (!boundary_grid_barrier(' not in src:
                raise AssertionError(f'{flags}: waves must use the shared grid-barrier verdict')
            print('PASS:', name, *flags)


if __name__ == '__main__':
    main()
