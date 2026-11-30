// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/graph.hpp"

namespace universal {
// Synthetic dense pre-norm FFN, not an Ornith architecture adapter. Names are
// the version-2 replay ABI. M=1 is GEMV; M>1 uses the identical ordered linear op.
inline Graph dense_ffn(uint64_t m, uint64_t d, uint64_t f, float epsilon) {
    GraphBuilder b;
    auto x = b.value("input", DType::F32, {m,d}, Storage::Input);
    auto scale = b.weight("norm_weight", {d});
    auto gate = b.weight("gate_weight", {f,d}), up = b.weight("up_weight", {f,d});
    auto down = b.weight("down_weight", {d,f});
    auto norm = b.value("norm", DType::F32, {m,d});
    auto g = b.value("gate", DType::F32, {m,f}), u = b.value("up", DType::F32, {m,f});
    auto act = b.value("act", DType::F32, {m,f}), ff = b.value("down", DType::F32, {m,d});
    auto out = b.value("output", DType::F32, {m,d});
    b.node(OpKind::RMSNorm, {x,scale}, {norm}, NormAttrs{epsilon}, "ffn.norm");
    b.node(OpKind::Linear, {norm,gate}, {g}, NoAttrs{}, "ffn.gate");
    b.node(OpKind::Linear, {norm,up}, {u}, NoAttrs{}, "ffn.up");
    b.node(OpKind::ActMul, {g,u}, {act}, NoAttrs{}, "ffn.act");
    b.node(OpKind::Linear, {act,down}, {ff}, NoAttrs{}, "ffn.down");
    b.node(OpKind::ResidualAdd, {x,ff}, {out}, NoAttrs{}, "ffn.residual");
    return b.finish({out});
}
} // namespace universal
