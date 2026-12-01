// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/autocut.hpp"
#include "vegajet/autopack.hpp"
#include "vegajet/ir.hpp"
#include "vegajet/transport.hpp"
#include "core/vj_error.hpp"
#include <iostream>
#include <type_traits>
#include <utility>

namespace ir = vegajet::ir;
namespace tr = vegajet::transport;
namespace cut = vegajet::cut;
static_assert(std::is_same_v<ir::Graph, universal::Graph>);
static_assert(std::is_same_v<ir::Node, universal::Node>);
static_assert(std::is_same_v<ir::WeightRef, universal::WeightRef>);
static_assert(std::is_same_v<ir::StateDesc, universal::StateDesc>);
static_assert(std::is_same_v<ir::Lowering, vegajet::status::Error (*)(const universal::Node&, universal::Graph&)>);
static_assert(!std::is_same_v<vegajet::status::Error, vegajet::Error>);
static_assert(!std::is_same_v<vegajet::status::ErrorCode, vegajet::ErrorCode>);
static_assert(static_cast<int>(ir::OpKind::GridBarrier) == 14);
static_assert(static_cast<int>(ir::OpKind::Softmax) == 15);
static_assert(static_cast<int>(ir::OpKind::SiLU) == 16);
static_assert(static_cast<int>(ir::OpKind::ExpertLinear) == 17);
static_assert(static_cast<int>(ir::OpKind::ExpertCombine) == 18);
static_assert(static_cast<int>(ir::OpKind::StateRead) == 19);
static_assert(static_cast<int>(ir::OpKind::StateWrite) == 20);
static_assert(std::is_same_v<decltype(std::declval<tr::Transport&>().submit(std::declval<const tr::Operation&>())),
                             tr::Submission>);
static_assert(std::is_same_v<decltype(std::declval<cut::OffloadBackend&>().compute(cut::Slot{}, cut::Compute{})),
                             tr::Submission>);
static_assert(
    std::is_same_v<decltype(std::declval<cut::OffloadBackend&>().wait(tr::Ticket{}, tr::Timeout{})), tr::WaitStatus>);
static_assert(vegajet::pack::kBlobAlignmentBytes == 2ull * 1024 * 1024);
static_assert(vegajet::pack::kUploadChunkBytes == 4ull * 1024 * 1024);

constexpr cut::WeightsView legacy_weights{cut::MatrixView{}, cut::MatrixView{}, cut::MatrixView{}};
static_assert(legacy_weights.gate_bias.data == nullptr && legacy_weights.up_bias.elements == 0 &&
              legacy_weights.down_bias.bytes == 0);
static_assert(legacy_weights.activation.kind == cut::ActivationKind::SwiGLU);
static_assert(legacy_weights.activation.alpha == 1.702f && legacy_weights.activation.limit == 7.0f);
static_assert(std::is_aggregate_v<cut::WeightsView>);

int main() {
    ir::Graph graph;
    tr::DeviceBuffer buffer;
    tr::Operation copy = tr::Copy{};
    tr::Operation sum = tr::AllReduce{};
    cut::RingConfig ring;
    if (graph.schema_version != 2 || buffer.device_index != tr::host_device || buffer.alignment_bytes != 1 ||
        ring.slot_count != 0 || ring.slot_bytes != 0 || !std::holds_alternative<tr::Copy>(copy) ||
        !std::holds_alternative<tr::AllReduce>(sum) || static_cast<bool>(vegajet::status::Error{}))
        return 1;
    std::cout << "contract headers: schema-2 identity, async signatures, units and error coexistence PASS\n";
}
