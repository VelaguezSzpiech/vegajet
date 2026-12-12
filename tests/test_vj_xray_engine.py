"""Exercise the producer's C++17 descriptor and measurement rules without GPU access."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROBE = r'''
#include "core/vm_xray_shape.hpp"
#include <cassert>
using namespace vegajet;
namespace xr = vmengine::xray;

int main() {
    vm::VjVmOpDesc program[5]{};
    program[0].opcode = program[1].opcode = vm::GemvQ8Dp4a;
    program[2].opcode = vm::LatentAttention;
    program[3].opcode = vm::GridBarrier;  // terminal: slot 4 must not contaminate the focus bucket
    program[4].opcode = vm::LatentAttention;
    const size_t n = xr::executed_ops(program, 5);
    assert(n == 4);
    uint32_t before[10]{}, after[10]{};
    before[9] = 50; after[9] = 300;  // 250 ticks elapsed
    after[1] = 9999; // shared bucket, which must not be assigned to either GEMV
    const auto times = xr::bucket_times(program, n, vm::LatentAttention, before, after, 25.0);
    assert(!times[0] && !times[1] && times[2] == 10.0 && !times[3]);
    const auto unsupported_clock = xr::bucket_times(program, n, vm::LatentAttention, before, after, 0.0);
    assert(!unsupported_clock[2]);
    before[9] = 350; // stale/reset sample is not a timing
    assert(!xr::bucket_times(program, n, vm::LatentAttention, before, after, 25.0)[2]);

    vm::LatentDesc lat{};
    lat.heads=11; lat.tokens=73; lat.rank=512; lat.rot_dim=64; lat.output_dim=256;
    lat.query=999; // used only internally for edge validation, not exported
    vm::AttnMaskDesc mask{};
    mask.ratio=1;
    constexpr uint64_t base=4096;
    std::vector<uint8_t> side(sizeof lat + sizeof mask);
    std::memcpy(side.data(), &lat, sizeof lat);
    std::memcpy(side.data()+sizeof lat, &mask, sizeof mask);
    auto& desc = program[2];
    desc.ptr0 = base; desc.ptr1 = base + sizeof lat; desc.flags = vm::F16LatentCache;
    const auto shape = xr::bound_shape(desc, base, side);
    assert(shape.inputs[0] == 999 && shape.bytes);
    assert(!xr::descriptor<vm::LatentDesc>(base+side.size(), base, side));
    program[0].ptr4 = 999;
    assert(xr::dependency(xr::bound_shape(program[0], base, side), shape));
    xr::Record row{"vj_vm_mla_block", 1, 2, 3, shape, times[2], {}, 1};
    row.write(stdout, 7);
    vm::IqGemvDesc g{};
    vm::VjExpertIqGemvDesc e{};
    e.x_stride = 3072;
    desc.opcode = vm::GemvIqPacked; desc.flags = vm::ExpertIndexed;
    desc.ptr1 = base + sizeof g;
    side.resize(sizeof g + sizeof e);
    std::memcpy(side.data(), &g, sizeof g);
    std::memcpy(side.data()+sizeof g, &e, sizeof e);
    assert(xr::bound_shape(desc, base, side).fields.find("\"x_stride\":3072") != std::string::npos);
}
'''


class EngineXray(unittest.TestCase):
    def test_device_counter_delta_and_bound_side_descriptor_json(self):
        cxx = shutil.which(os.environ.get('CXX', 'c++'))
        if not cxx:
            self.skipTest('a C++17 compiler is required for the native producer test')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'probe'
            result = subprocess.run([cxx, '-std=c++17', '-I', str(ROOT), '-x', 'c++', '-', '-o', str(path)],
                                    input=PROBE, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            output = subprocess.run([str(path)], text=True, capture_output=True, check=True).stdout
        row = json.loads(output)
        self.assertEqual((row['step'], row['rank'], row['time_us'], row['timing']), (7, 1, 10.0, 'device_bucket'))
        self.assertEqual((row['shape']['tokens'], row['shape']['rank'], row['shape']['format']), (73, 512, 'f16'))
        self.assertEqual(row['producers'], [[2, 1]])
        self.assertNotIn('999', output)
