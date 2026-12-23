// SPDX-License-Identifier: AGPL-3.0-only
// CPU verifier for the pack produced by test_ds41_mtp_keep44.py.
#include "core/ds41_bringup.hpp"
#include "core/vm_weight_upload.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace vegajet;
using quant::NativeFormat;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s (%s): %s\n", __LINE__, #x, name.c_str(), err.c_str()); return 1; } } while (0)

int main(int argc, char** argv) {
    vmengine::WeightStreamer ws;
    std::string name, err;
    CHECK(argc == 2 && ws.open(argv[1], &err));
    const auto& idx = ws.pack_index();
    for (unsigned s = 0; s < 3; ++s) {
        std::vector<uint32_t> ids;
        for (unsigned i = 0; i < 44; ++i) ids.push_back((87 + s * 13 + i * 29) % 128);
        std::sort(ids.begin(), ids.end());
        CHECK(bringup::pack_expert_ids(idx, true, s) == ids);
        const auto src = "mtp." + std::to_string(s) + ".ffn.";
        const auto blk = "blk." + std::to_string(s + 1) + ".";
        const char* leaves[] = {"weight", "bias", "bias_vl"};
        const char* roles[] = {"ffn_gate_inp.weight", "exp_probs_b.bias", "exp_probs_b_vl.bias"};
        for (unsigned r = 0; r < 3; ++r) {
            name = blk + roles[r];
            CHECK(ws.find(name));
            const auto* disk = idx.find(src + "gate." + leaves[r]);
            CHECK(disk && disk->rows == 128 && !disk->converted);
            const unsigned cols = r ? 1 : 64;
            vmengine::TensorImage img;
            CHECK(ws.image(name, NativeFormat::VJ_Q8_DP4A, false, 0, 44, &img, &err));
            CHECK(img.bytes.size() == 44 * cols * sizeof(float));
            for (unsigned k = 0; k < 44; ++k) for (unsigned c = 0; c < cols; ++c) {
                float value;
                std::memcpy(&value, img.bytes.data() + (k * cols + c) * sizeof(float), sizeof(float));
                CHECK(value == float(100000 * r + 10000 * s + 64 * ids[k] + c));
            }
        }
        const char* banks[] = {"ffn_gate_exps.weight", "ffn_down_exps.weight", "ffn_up_exps.weight"};
        for (unsigned w = 1; w <= 3; ++w) {
            name = blk + banks[w - 1];
            const auto* info = ws.find(name);
            CHECK(info && info->ne[2] == 44);
            const auto fmt = w == 2 ? NativeFormat::VJ_Q3_DOT8 : NativeFormat::VJ_Q2_DOT8;
            vmengine::TensorImage img;
            CHECK(ws.image_experts(name, fmt, 44, 4, 0, 4, &img, &err, 1));
            const unsigned row = w == 2 ? 24 : 16;
            CHECK(img.plane_off.size() == 2 && img.plane_off[1] == 44 * (4 * row + 16));
            // Decode the low two bits of each even column: the endpoints are 0 and 3 (7 for Q3).
            for (unsigned k = 0; k < 44; ++k) for (unsigned r = 0; r < 4; ++r) {
                const auto* q = img.bytes.data() + k * (4 * row + 16) + r * row;
                const unsigned tag = 1024 * s + 128 * w + ids[k];
                for (unsigned i = 0; i < 16; ++i)
                    CHECK(((q[i / 2] >> (4 * (i % 2))) & 3u) == 3 * ((tag >> i) & 1u));
            }
        }
    }
    std::puts("PASS: 3 x 44 source IDs, router rows, both biases and all w1/w2/w3 slabs aligned");
}
