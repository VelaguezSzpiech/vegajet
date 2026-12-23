// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_loader.hpp"
#include "core/quant_repacker.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::ds41_iq1m {
namespace {

bool file_exists(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0;
}

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool pread_all(int fd, void* dst, uint64_t bytes, uint64_t off) {
    auto* out = static_cast<uint8_t*>(dst);
    while (bytes > 0) {
        const ssize_t got = ::pread(fd, out, static_cast<size_t>(bytes), static_cast<off_t>(off));
        if (got <= 0) return false;
        out += got;
        off += static_cast<uint64_t>(got);
        bytes -= static_cast<uint64_t>(got);
    }
    return true;
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool is_routed_expert_tensor(const std::string& name) {
    return ends_with(name, ".ffn_gate_exps.weight") ||
           ends_with(name, ".ffn_up_exps.weight") ||
           ends_with(name, ".ffn_down_exps.weight");
}

void split_even_range(uint64_t total, uint32_t rank, uint64_t& start, uint64_t& count) {
    const uint64_t base = total / kTpWorld;
    const uint64_t rem = total % kTpWorld;
    start = base * rank + std::min<uint64_t>(rank, rem);
    count = base + (rank < rem ? 1 : 0);
}

// 3 / 2 / 3 split across 8 output groups.
void split_323_groups(uint32_t rank, uint64_t& g_start, uint64_t& g_count) {
    constexpr uint64_t kStarts[kTpWorld] = {0, 3, 5};
    constexpr uint64_t kCounts[kTpWorld] = {3, 2, 3};
    g_start = kStarts[rank];
    g_count = kCounts[rank];
}

// Finds the "-NNNNN-of-NNNNN" suffix position in a split GGUF filename.
size_t find_split_tag(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    const size_t base = slash == std::string::npos ? 0 : slash + 1;
    for (size_t i = path.size(); i-- > base;) {
        if (i + 15 > path.size()) continue;
        bool ok = path[i] == '-' && path.compare(i + 6, 4, "-of-") == 0;
        for (size_t k : {1, 2, 3, 4, 5, 10, 11, 12, 13, 14})
            ok = ok && path[i + k] >= '0' && path[i + k] <= '9';
        if (ok) return i;
    }
    return std::string::npos;
}

} // namespace

bool compute_expert_slice(uint32_t inter_total, uint32_t expert_id, uint32_t rank, bool resident,
                          ExpertShardSlice& out) {
    out = ExpertShardSlice{};
    if (rank >= kTpWorld || inter_total == 0 || (inter_total % kIqBlockElems) != 0) return false;
    const uint32_t nblk = inter_total / kIqBlockElems;
    if (resident) {
        if (nblk % kTpWorld != 0) return false;
        const uint32_t per = nblk / kTpWorld;
        out.inter_start = rank * per * kIqBlockElems;
        out.inter_len = per * kIqBlockElems;
        return true;
    }
    // Cold RAM tier: alternating 4/2/3 (even) and 3/2/4 (odd) in units of nblk/9 (exact for 2304 = 9*256).
    if (nblk % 9 == 0) {
        const uint32_t u = nblk / 9;
        const uint32_t w_even[kTpWorld] = {4 * u, 2 * u, 3 * u};
        const uint32_t w_odd[kTpWorld] = {3 * u, 2 * u, 4 * u};
        const uint32_t* w = (expert_id & 1u) ? w_odd : w_even;
        uint32_t off = 0;
        for (uint32_t r = 0; r < rank; ++r) off += w[r];
        out.inter_start = off * kIqBlockElems;
        out.inter_len = w[rank] * kIqBlockElems;
        return true;
    }
    // General fallback for synthetic non-9-multiple block counts: split blocks evenly.
    if (nblk < kTpWorld) return false;
    uint64_t s = 0, c = 0;
    split_even_range(nblk, rank, s, c);
    out.inter_start = static_cast<uint32_t>(s) * kIqBlockElems;
    out.inter_len = static_cast<uint32_t>(c) * kIqBlockElems;
    return true;
}

ExpertBlobLayout compute_expert_blob_layout(uint32_t hidden, uint32_t inter_start, uint32_t inter_len,
                                            uint32_t gate_type, uint32_t up_type, uint32_t down_type) {
    ExpertBlobLayout l{};
    if (!is_supported_expert_iq_type(gate_type) || !is_supported_expert_iq_type(up_type) ||
        !is_supported_expert_iq_type(down_type))
        return l;
    const uint64_t g_rb = ggml_row_bytes(gate_type, hidden);
    const uint64_t u_rb = ggml_row_bytes(up_type, hidden);
    const uint64_t d_rb = ggml_row_bytes(down_type, inter_len);
    if (!g_rb || !u_rb || !d_rb || hidden == 0 || inter_len == 0) return l;

    l.gate_type = gate_type;
    l.up_type = up_type;
    l.down_type = down_type;
    l.hidden = hidden;
    l.inter_start = inter_start;
    l.inter_len = inter_len;
    l.gate_off = 0;
    l.gate_bytes = static_cast<uint64_t>(inter_len) * g_rb;
    l.up_off = align_up(l.gate_off + l.gate_bytes, kBlobPlaneAlign);
    l.up_bytes = static_cast<uint64_t>(inter_len) * u_rb;
    l.down_off = align_up(l.up_off + l.up_bytes, kBlobPlaneAlign);
    l.down_bytes = static_cast<uint64_t>(hidden) * d_rb;
    l.total_bytes = align_up(l.down_off + l.down_bytes, kBlobPlaneAlign);
    return l;
}

const char* dense_split_mode_name(DenseSplitMode m) {
    switch (m) {
        case DenseSplitMode::CpuRam: return "CpuRam";
        case DenseSplitMode::RowSplitEven: return "RowSplitEven";
        case DenseSplitMode::ColSplitEven: return "ColSplitEven";
        case DenseSplitMode::GroupSplit323: return "GroupSplit323";
        case DenseSplitMode::Replicated: return "Replicated";
    }
    return "?";
}

DenseSplitMode classify_dense_split(const std::string& name) {
    if (name == "token_embd.weight") return DenseSplitMode::CpuRam;
    if (ends_with(name, ".indexer.attn_q_b.weight")) return DenseSplitMode::Replicated;
    if (name == "output.weight") return DenseSplitMode::RowSplitEven;
    if (ends_with(name, ".ffn_gate_shexp.weight") || ends_with(name, ".ffn_up_shexp.weight"))
        return DenseSplitMode::RowSplitEven;
    if (ends_with(name, ".ffn_down_shexp.weight") || ends_with(name, ".engram_kv.weight"))
        return DenseSplitMode::ColSplitEven;
    if (ends_with(name, ".attn_q_b.weight") || ends_with(name, ".attn_output_a.weight") ||
        ends_with(name, ".attn_output_b.weight"))
        return DenseSplitMode::GroupSplit323;
    return DenseSplitMode::Replicated;
}

GgufShardSet::~GgufShardSet() { close(); }

void GgufShardSet::close() {
    for (auto& s : shards_) {
        if (s.fd >= 0) {
            ::close(s.fd);
            s.fd = -1;
        }
        if (s.reader) s.reader->close();
    }
    shards_.clear();
    tensors_.clear();
    tensor_shard_slot_.clear();
    tensor_by_name_.clear();
    meta_ = ModelMeta{};
    all_shards_open_ = false;
}

bool GgufShardSet::parse_metadata(const GgufFile& f, std::string* err) {
    meta_ = ModelMeta{};
    meta_.arch = f.architecture();
    if (meta_.arch.empty()) return set_err(err, "missing general.architecture in GGUF shard 1");
    f.get_str("general.name", meta_.name);
    meta_.split_no = f.split_no();
    meta_.split_count = f.split_count();
    f.get_u64("split.tensors.count", meta_.split_tensors_count);

    auto req_u = [&](const char* k, uint32_t& out) -> bool {
        uint64_t v = 0;
        if (!f.get_arch_u64(k, v) || v > UINT32_MAX) return set_err(err, "missing/invalid key: " + meta_.arch + "." + k);
        out = static_cast<uint32_t>(v);
        return true;
    };
    auto opt_u = [&](const char* k, uint32_t& out) {
        uint64_t v = 0;
        if (f.get_arch_u64(k, v) && v <= UINT32_MAX) out = static_cast<uint32_t>(v);
    };
    auto opt_u64 = [&](const char* k, uint64_t& out) {
        uint64_t v = 0;
        if (f.get_arch_u64(k, v)) out = v;
    };
    auto opt_f = [&](const char* k, double& out) {
        double v = 0;
        if (f.get_arch_f64(k, v)) out = v;
    };

    if (!req_u("block_count", meta_.n_layers)) return false;
    opt_u64("context_length", meta_.context_length);
    if (!req_u("embedding_length", meta_.hidden)) return false;
    if (!req_u("attention.head_count", meta_.n_heads)) return false;
    opt_u("attention.head_count_kv", meta_.n_kv_heads);
    opt_u("attention.key_length", meta_.key_len);
    opt_u("attention.value_length", meta_.val_len);
    opt_u("attention.q_lora_rank", meta_.q_lora_rank);
    opt_u("rope.dimension_count", meta_.rope_dim);
    opt_f("rope.freq_base", meta_.rope_freq_base);
    f.get_str(meta_.arch + ".rope.scaling.type", meta_.rope_scaling_type);
    opt_f("rope.scaling.factor", meta_.rope_factor);
    opt_u64("rope.scaling.original_context_length", meta_.rope_orig_ctx);
    opt_f("rope.scaling.yarn_beta_fast", meta_.yarn_beta_fast);
    opt_f("rope.scaling.yarn_beta_slow", meta_.yarn_beta_slow);
    opt_f("attention.layer_norm_rms_epsilon", meta_.rms_eps);
    opt_u("attention.sliding_window", meta_.sliding_window);

    if (!req_u("expert_count", meta_.n_experts)) return false;
    if (!req_u("expert_used_count", meta_.top_k)) return false;
    opt_u("expert_gating_func", meta_.expert_gating_func);
    if (!req_u("expert_feed_forward_length", meta_.expert_ff)) return false;
    opt_u("expert_shared_count", meta_.shared_count);
    opt_f("expert_weights_scale", meta_.expert_weights_scale);
    {
        uint64_t wn = 0;
        if (f.get_arch_u64("expert_weights_norm", wn)) meta_.expert_weights_norm = (wn != 0);
    }

    auto read_f32_arr = [&](const char* suffix, std::vector<float>& out) {
        const GgufValue* v = f.find(meta_.arch + "." + suffix);
        if (v && v->is_array()) {
            out.reserve(v->arr_num.size());
            for (double x : v->arr_num) out.push_back(static_cast<float>(x));
        }
    };
    auto read_u32_arr = [&](const char* suffix, std::vector<uint32_t>& out) {
        const GgufValue* v = f.find(meta_.arch + "." + suffix);
        if (v && v->is_array()) {
            out.reserve(v->arr_num.size());
            for (double x : v->arr_num) out.push_back(static_cast<uint32_t>(x));
        }
    };

    read_f32_arr("swiglu_clamp_exp", meta_.swiglu_clamp_exp);
    read_f32_arr("swiglu_clamp_shexp", meta_.swiglu_clamp_shexp);
    opt_u("attention.indexer.head_count", meta_.idx_heads);
    opt_u("attention.indexer.key_length", meta_.idx_key_len);
    opt_u("attention.indexer.top_k", meta_.idx_top_k);
    opt_u("attention.indexer.candidate_block_size", meta_.idx_cand_block);
    opt_u("attention.indexer.candidate_top_k_blocks", meta_.idx_cand_topk_blocks);
    opt_u("attention.indexer.candidate_source_layer", meta_.idx_cand_src_layer);
    opt_u("attention.output_group_count", meta_.o_groups);
    opt_u("attention.output_lora_rank", meta_.o_lora_rank);
    opt_f("attention.compress_rope_freq_base", meta_.compress_rope_base);
    f.read_int_array(meta_.arch + ".attention.compress_ratios", meta_.compress_ratios);
    read_u32_arr("attention.kv_source_layers", meta_.kv_source_layers);
    read_u32_arr("attention.indexer.source_layers", meta_.idx_source_layers);

    opt_u("hyper_connection.count", meta_.hc_count);
    opt_u("hyper_connection.sinkhorn_iterations", meta_.hc_sinkhorn_iters);
    opt_f("hyper_connection.epsilon", meta_.hc_eps);

    read_u32_arr("ple.layers", meta_.ple_layers);
    opt_u("ple.ngram_size", meta_.ple_ngram_size);
    opt_u("ple.heads_per_ngram", meta_.ple_heads_per_ngram);
    opt_u("embedding_length_per_layer_input", meta_.ple_dim);
    opt_u("engram.pad_token_id", meta_.engram_pad_id);

    if (const GgufValue* tok = f.find("tokenizer.ggml.tokens"); tok && tok->is_array()) {
        meta_.vocab_size = static_cast<uint32_t>(tok->arr_len);
    }
    return true;
}

void GgufShardSet::index_shard_tensors(uint32_t shard_slot, const GgufFile& gf) {
    for (GgufTensorInfo t : gf.tensors()) {
        t.shard = shards_[shard_slot].split_no;
        if (tensor_by_name_.count(t.name)) continue;
        tensor_by_name_.emplace(t.name, tensors_.size());
        tensors_.push_back(std::move(t));
        tensor_shard_slot_.push_back(shard_slot);
    }
}

bool GgufShardSet::open_metadata_only(const std::string& shard1_path, std::string* err) {
    close();
    if (file_exists(shard1_path + ".aria2"))
        return set_err(err, shard1_path + ": incomplete download (.aria2 present)");
    auto gf = std::make_unique<GgufFile>();
    if (!gf->open(shard1_path)) return set_err(err, gf->error());
    if (!parse_metadata(*gf, err)) return false;

    const int fd = ::open(shard1_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return set_err(err, shard1_path + ": failed to open fd");
    OpenShard s;
    s.path = shard1_path;
    s.fd = fd;
    s.file_size = gf->file_size();
    s.data_offset = gf->data_offset();
    s.split_no = gf->split_no();
    s.reader = std::move(gf);
    shards_.push_back(std::move(s));
    index_shard_tensors(0, *shards_[0].reader);
    all_shards_open_ = (meta_.split_count <= 1);
    return true;
}

bool GgufShardSet::open_all_shards(const std::string& shard1_path, std::string* err) {
    if (!open_metadata_only(shard1_path, err)) return false;
    if (meta_.split_count <= 1) {
        all_shards_open_ = true;
        return true;
    }
    if (meta_.split_no != 0)
        return set_err(err, shard1_path + ": expected shard 1 (split.no == 0)");
    const size_t at = find_split_tag(shard1_path);
    if (at == std::string::npos)
        return set_err(err, shard1_path + ": split.count > 1 but missing -NNNNN-of-NNNNN tag");
    if (std::stoul(shard1_path.substr(at + 11, 5)) != meta_.split_count)
        return set_err(err, shard1_path + ": filename shard count disagrees with split.count");

    for (uint32_t s = 1; s < meta_.split_count; ++s) {
        char idx[16];
        std::snprintf(idx, sizeof(idx), "%05u", s + 1);
        std::string sib = shard1_path;
        sib.replace(at + 1, 5, idx);
        if (file_exists(sib + ".aria2")) {
            close();
            return set_err(err, sib + ": incomplete download (.aria2 present)");
        }
        auto gf = std::make_unique<GgufFile>();
        if (!gf->open(sib)) {
            const std::string e = gf->error();
            close();
            return set_err(err, "shard " + std::to_string(s + 1) + ": " + e);
        }
        if (gf->split_count() != meta_.split_count || gf->split_no() != s) {
            close();
            return set_err(err, sib + ": mismatched split.no / split.count");
        }
        const int fd = ::open(sib.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            close();
            return set_err(err, sib + ": failed to open fd");
        }
        const uint32_t slot = static_cast<uint32_t>(shards_.size());
        OpenShard os;
        os.path = sib;
        os.fd = fd;
        os.file_size = gf->file_size();
        os.data_offset = gf->data_offset();
        os.split_no = s;
        os.reader = std::move(gf);
        shards_.push_back(std::move(os));
        index_shard_tensors(slot, *shards_[slot].reader);
    }

    if (meta_.split_tensors_count > 0 && tensors_.size() != meta_.split_tensors_count) {
        const size_t got = tensors_.size();
        const uint64_t want = meta_.split_tensors_count;
        close();
        return set_err(err, "tensor count mismatch: got " + std::to_string(got) +
                            ", expected " + std::to_string(want));
    }
    if (const auto* te = find_tensor("token_embd.weight"); te && te->n_dims >= 2 && meta_.vocab_size == 0) {
        meta_.vocab_size = static_cast<uint32_t>(te->ne[1]);
    }
    all_shards_open_ = true;
    return true;
}

const GgufTensorInfo* GgufShardSet::find_tensor(const std::string& name) const {
    auto it = tensor_by_name_.find(name);
    return it == tensor_by_name_.end() ? nullptr : &tensors_[it->second];
}

bool GgufShardSet::pread_tensor_range(const GgufTensorInfo& t, uint64_t rel_off, uint64_t bytes,
                                      void* dst, std::string* err) const {
    auto it = tensor_by_name_.find(t.name);
    if (it == tensor_by_name_.end()) return set_err(err, "unknown tensor: " + t.name);
    const OpenShard& sh = shards_[tensor_shard_slot_[it->second]];
    const uint64_t tb = t.n_bytes();
    if (tb == 0 || rel_off > tb || bytes > tb - rel_off)
        return set_err(err, t.name + ": read range out of tensor bounds");
    const uint64_t file_off = sh.data_offset + t.offset + rel_off;
    if (file_off > sh.file_size || bytes > sh.file_size - file_off)
        return set_err(err, t.name + ": read range out of shard EOF");
    if (bytes == 0) return true;
    if (!pread_all(sh.fd, dst, bytes, file_off))
        return set_err(err, t.name + ": pread failed on " + sh.path);
    return true;
}

bool GgufShardSet::stream_expert_blob(uint32_t layer, uint32_t expert, uint32_t rank, bool resident,
                                      void* dst, size_t dst_cap, ExpertBlobLayout* out_layout,
                                      std::string* err) const {
    if (rank >= kTpWorld) return set_err(err, "stream_expert_blob: rank >= 3");
    if (layer >= meta_.n_layers || expert >= meta_.n_experts)
        return set_err(err, "stream_expert_blob: layer or expert out of range");

    const std::string pfx = "blk." + std::to_string(layer) + ".";
    const GgufTensorInfo* tg = find_tensor(pfx + "ffn_gate_exps.weight");
    const GgufTensorInfo* tu = find_tensor(pfx + "ffn_up_exps.weight");
    const GgufTensorInfo* td = find_tensor(pfx + "ffn_down_exps.weight");
    if (!tg || !tu || !td)
        return set_err(err, "stream_expert_blob: missing expert tensors for layer " + std::to_string(layer));

    // GGUF 3D dims: gate/up = [hidden, expert_ff, n_experts], down = [expert_ff, hidden, n_experts]
    const uint32_t hidden = static_cast<uint32_t>(tg->ne[0]);
    const uint32_t inter_total = static_cast<uint32_t>(tg->ne[1]);
    if (tu->ne[0] != hidden || tu->ne[1] != inter_total ||
        td->ne[0] != inter_total || td->ne[1] != hidden ||
        tg->ne[2] <= expert || tu->ne[2] <= expert || td->ne[2] <= expert) {
        return set_err(err, "stream_expert_blob: inconsistent expert tensor shapes");
    }

    ExpertShardSlice sl{};
    if (!compute_expert_slice(inter_total, expert, rank, resident, sl))
        return set_err(err, "stream_expert_blob: invalid expert slice geometry");

    const ExpertBlobLayout lay = compute_expert_blob_layout(
        hidden, sl.inter_start, sl.inter_len, tg->type, tu->type, td->type);
    if (!lay.valid()) return set_err(err, "stream_expert_blob: unsupported expert IQ type or alignment");
    if (dst_cap < lay.total_bytes)
        return set_err(err, "stream_expert_blob: destination buffer too small");
    if (out_layout) *out_layout = lay;

    auto* base = static_cast<uint8_t*>(dst);
    // Zero alignment padding gaps for deterministic blobs.
    if (lay.up_off > lay.gate_off + lay.gate_bytes)
        std::memset(base + lay.gate_off + lay.gate_bytes, 0, lay.up_off - (lay.gate_off + lay.gate_bytes));
    if (lay.down_off > lay.up_off + lay.up_bytes)
        std::memset(base + lay.up_off + lay.up_bytes, 0, lay.down_off - (lay.up_off + lay.up_bytes));
    if (lay.total_bytes > lay.down_off + lay.down_bytes)
        std::memset(base + lay.down_off + lay.down_bytes, 0, lay.total_bytes - (lay.down_off + lay.down_bytes));

    // 1. Gate rows [inter_start, inter_start + inter_len) of expert `expert` (contiguous in GGUF!).
    const uint64_t g_rb = ggml_row_bytes(tg->type, hidden);
    const uint64_t g_exp_bytes = static_cast<uint64_t>(inter_total) * g_rb;
    const uint64_t g_off = static_cast<uint64_t>(expert) * g_exp_bytes + static_cast<uint64_t>(sl.inter_start) * g_rb;
    if (!pread_tensor_range(*tg, g_off, lay.gate_bytes, base + lay.gate_off, err)) return false;

    // 2. Up rows [inter_start, inter_start + inter_len) of expert `expert` (contiguous in GGUF!).
    const uint64_t u_rb = ggml_row_bytes(tu->type, hidden);
    const uint64_t u_exp_bytes = static_cast<uint64_t>(inter_total) * u_rb;
    const uint64_t u_off = static_cast<uint64_t>(expert) * u_exp_bytes + static_cast<uint64_t>(sl.inter_start) * u_rb;
    if (!pread_tensor_range(*tu, u_off, lay.up_bytes, base + lay.up_off, err)) return false;

    // 3. Down column-blocks [inter_start, inter_start + inter_len) across all `hidden` rows.
    // Read one expert of `down` in bounded row chunks (~256 rows = <128 KB) and copy the column slice per row.
    const uint64_t d_full_rb = ggml_row_bytes(td->type, inter_total);
    const uint64_t d_col_off = ggml_row_bytes(td->type, sl.inter_start);
    const uint64_t d_slice_rb = ggml_row_bytes(td->type, sl.inter_len);
    const uint64_t d_exp_off = static_cast<uint64_t>(expert) * static_cast<uint64_t>(hidden) * d_full_rb;

    constexpr uint32_t kRowChunk = 256;
    std::vector<uint8_t> tmp(static_cast<size_t>(kRowChunk) * d_full_rb);
    uint8_t* down_dst = base + lay.down_off;
    for (uint32_t r0 = 0; r0 < hidden; r0 += kRowChunk) {
        const uint32_t rn = std::min(kRowChunk, hidden - r0);
        if (!pread_tensor_range(*td, d_exp_off + static_cast<uint64_t>(r0) * d_full_rb,
                                static_cast<uint64_t>(rn) * d_full_rb, tmp.data(), err))
            return false;
        for (uint32_t r = 0; r < rn; ++r) {
            std::memcpy(down_dst + static_cast<uint64_t>(r0 + r) * d_slice_rb,
                        tmp.data() + static_cast<uint64_t>(r) * d_full_rb + d_col_off,
                        static_cast<size_t>(d_slice_rb));
        }
    }
    return true;
}

bool GgufShardSet::stream_dense_slice(const std::string& name, uint32_t rank, std::vector<uint8_t>& out,
                                      DenseSlice* out_slice, std::string* err) const {
    if (rank >= kTpWorld) return set_err(err, "stream_dense_slice: rank >= 3");
    const GgufTensorInfo* t = find_tensor(name);
    if (!t) return set_err(err, "stream_dense_slice: tensor not found: " + name);
    const DenseSplitMode mode = classify_dense_split(name);
    DenseSlice sl{};
    sl.mode = mode;

    const uint64_t full = t->n_bytes();
    if (mode == DenseSplitMode::CpuRam || mode == DenseSplitMode::Replicated) {
        sl.offset_elems = 0;
        sl.count_elems = t->n_elems();
        sl.bytes = full;
        out.resize(static_cast<size_t>(full));
        if (!pread_tensor_range(*t, 0, full, out.data(), err)) return false;
        if (out_slice) *out_slice = sl;
        return true;
    }

    if (mode == DenseSplitMode::RowSplitEven) {
        const uint64_t cols = t->ne[0];
        const uint64_t rows = t->ne[1];
        const uint64_t rb = ggml_row_bytes(t->type, cols);
        if (!rb) return set_err(err, name + ": invalid row bytes");
        uint64_t r0 = 0, rn = 0;
        split_even_range(rows, rank, r0, rn);
        sl.offset_elems = r0;
        sl.count_elems = rn;
        sl.bytes = rn * rb;
        out.resize(static_cast<size_t>(sl.bytes));
        if (!pread_tensor_range(*t, r0 * rb, sl.bytes, out.data(), err)) return false;
        if (out_slice) *out_slice = sl;
        return true;
    }

    if (mode == DenseSplitMode::ColSplitEven) {
        const uint64_t cols = t->ne[0];
        const uint64_t rows = t->ne[1];
        const GgmlTypeTraits tr = ggml_type_traits(t->type);
        if (!tr.block_elems || (cols % tr.block_elems) != 0)
            return set_err(err, name + ": unaligned columns for ColSplitEven");
        const uint64_t nblk = cols / tr.block_elems;
        uint64_t b0 = 0, bn = 0;
        split_even_range(nblk, rank, b0, bn);
        const uint64_t full_rb = nblk * tr.block_bytes;
        const uint64_t col_off = b0 * tr.block_bytes;
        const uint64_t slice_rb = bn * tr.block_bytes;
        sl.offset_elems = b0 * tr.block_elems;
        sl.count_elems = bn * tr.block_elems;
        sl.bytes = rows * slice_rb;
        out.resize(static_cast<size_t>(sl.bytes));

        constexpr uint64_t kChunk = 256;
        std::vector<uint8_t> tmp(static_cast<size_t>(std::min(kChunk, rows) * full_rb));
        for (uint64_t r0 = 0; r0 < rows; r0 += kChunk) {
            const uint64_t rn = std::min(kChunk, rows - r0);
            if (!pread_tensor_range(*t, r0 * full_rb, rn * full_rb, tmp.data(), err)) return false;
            for (uint64_t r = 0; r < rn; ++r) {
                std::memcpy(out.data() + (r0 + r) * slice_rb,
                            tmp.data() + r * full_rb + col_off,
                            static_cast<size_t>(slice_rb));
            }
        }
        if (out_slice) *out_slice = sl;
        return true;
    }

    if (mode == DenseSplitMode::GroupSplit323) {
        uint64_t g0 = 0, gn = 0;
        split_323_groups(rank, g0, gn);
        if (ends_with(name, ".attn_q_b.weight")) {
            // [q_lora, 32768] -> 8 groups of 4096 rows
            const uint64_t cols = t->ne[0], rows = t->ne[1];
            if (rows % 8 != 0) return set_err(err, name + ": rows not divisible by 8 groups");
            const uint64_t rpg = rows / 8;
            const uint64_t rb = ggml_row_bytes(t->type, cols);
            sl.offset_elems = g0 * rpg;
            sl.count_elems = gn * rpg;
            sl.bytes = sl.count_elems * rb;
            out.resize(static_cast<size_t>(sl.bytes));
            if (!pread_tensor_range(*t, sl.offset_elems * rb, sl.bytes, out.data(), err)) return false;
        } else if (ends_with(name, ".attn_output_a.weight")) {
            // 3D [4096, 1024, 8] -> contiguous slices along ne[2] = 8 groups
            if (t->n_dims < 3 || t->ne[2] != 8) return set_err(err, name + ": expected 8 groups on ne[2]");
            const uint64_t group_bytes = full / 8;
            sl.offset_elems = g0;
            sl.count_elems = gn;
            sl.bytes = gn * group_bytes;
            out.resize(static_cast<size_t>(sl.bytes));
            if (!pread_tensor_range(*t, g0 * group_bytes, sl.bytes, out.data(), err)) return false;
        } else if (ends_with(name, ".attn_output_b.weight")) {
            // [8192, 5120] -> 8 groups of 1024 cols (each 1024 = 4*256 exact Q5_K blocks!)
            const uint64_t cols = t->ne[0], rows = t->ne[1];
            if (cols % 8 != 0) return set_err(err, name + ": cols not divisible by 8 groups");
            const uint64_t cpg = cols / 8;
            const uint64_t full_rb = ggml_row_bytes(t->type, cols);
            const uint64_t col_off = ggml_row_bytes(t->type, g0 * cpg);
            const uint64_t slice_rb = ggml_row_bytes(t->type, gn * cpg);
            if (!full_rb || !slice_rb) return set_err(err, name + ": unaligned Q5_K group cols");
            sl.offset_elems = g0 * cpg;
            sl.count_elems = gn * cpg;
            sl.bytes = rows * slice_rb;
            out.resize(static_cast<size_t>(sl.bytes));
            constexpr uint64_t kChunk = 256;
            std::vector<uint8_t> tmp(static_cast<size_t>(std::min(kChunk, rows) * full_rb));
            for (uint64_t r0 = 0; r0 < rows; r0 += kChunk) {
                const uint64_t rn = std::min(kChunk, rows - r0);
                if (!pread_tensor_range(*t, r0 * full_rb, rn * full_rb, tmp.data(), err)) return false;
                for (uint64_t r = 0; r < rn; ++r) {
                    std::memcpy(out.data() + (r0 + r) * slice_rb,
                                tmp.data() + r * full_rb + col_off,
                                static_cast<size_t>(slice_rb));
                }
            }
        } else {
            return set_err(err, name + ": unexpected tensor for GroupSplit323");
        }
        if (out_slice) *out_slice = sl;
        return true;
    }

    return set_err(err, name + ": unhandled DenseSplitMode");
}

DenseSplitReport GgufShardSet::build_dense_report() const {
    DenseSplitReport rep{};
    for (const auto& t : tensors_) {
        if (is_routed_expert_tensor(t.name)) continue;
        DenseTensorAudit a{};
        a.name = t.name;
        a.type = t.type;
        a.mode = classify_dense_split(t.name);
        a.full_bytes = t.n_bytes();
        rep.total_full_bytes += a.full_bytes;

        switch (a.mode) {
            case DenseSplitMode::CpuRam:
                rep.cpu_ram_bytes += a.full_bytes;
                break;
            case DenseSplitMode::Replicated:
                a.replicated = true;
                for (uint32_t r = 0; r < kTpWorld; ++r) a.card_bytes[r] = a.full_bytes;
                rep.replicated_unique_bytes += a.full_bytes;
                rep.replicated_extra_vram_bytes += (kTpWorld - 1) * a.full_bytes;
                break;
            case DenseSplitMode::RowSplitEven: {
                const uint64_t rb = ggml_row_bytes(t.type, t.ne[0]);
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    uint64_t s = 0, c = 0;
                    split_even_range(t.ne[1], r, s, c);
                    a.card_bytes[r] = c * rb;
                }
                break;
            }
            case DenseSplitMode::ColSplitEven: {
                const GgmlTypeTraits tr = ggml_type_traits(t.type);
                const uint64_t nblk = tr.block_elems ? t.ne[0] / tr.block_elems : 0;
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    uint64_t s = 0, c = 0;
                    split_even_range(nblk, r, s, c);
                    a.card_bytes[r] = t.ne[1] * c * tr.block_bytes;
                }
                break;
            }
            case DenseSplitMode::GroupSplit323: {
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    uint64_t g0 = 0, gn = 0;
                    split_323_groups(r, g0, gn);
                    a.card_bytes[r] = (a.full_bytes / 8) * gn;
                }
                break;
            }
        }
        for (uint32_t r = 0; r < kTpWorld; ++r) rep.card_total_bytes[r] += a.card_bytes[r];
        rep.tensors.push_back(std::move(a));
    }
    return rep;
}

bool GgufShardSet::decode_embedding_row(uint32_t token_id, uint32_t vocab_size, uint32_t hidden,
                                        uint32_t embd_type, const uint8_t* cpu_embd_base,
                                        float* dst_f32, std::string* err) {
    if (!cpu_embd_base || !dst_f32) return set_err(err, "decode_embedding_row: null buffer");
    if (token_id >= vocab_size) return set_err(err, "decode_embedding_row: token_id out of range");
    const uint64_t rb = ggml_row_bytes(embd_type, hidden);
    if (!rb) return set_err(err, "decode_embedding_row: invalid embedding type/hidden");
    const auto& reg = quant::DecoderRegistry::instance();
    if (!reg.decode_row_f32(static_cast<quant::DiskQuantType>(embd_type),
                            cpu_embd_base + static_cast<uint64_t>(token_id) * rb, dst_f32, hidden)) {
        return set_err(err, "decode_embedding_row: decoder failed");
    }
    return true;
}

ram::Result register_expert_blob(ram::Tier& tier, uint32_t layer, uint32_t expert, uint32_t rank,
                                 const void* blob_ptr, size_t blob_bytes, bool resident) {
    if (rank >= kTpWorld || !blob_ptr || blob_bytes == 0) return ram::Result::invalid;
    const ram::Key k{layer, expert, rank};
    return tier.add(k, blob_ptr, blob_bytes, resident ? rank : ram::any_rank);
}

} // namespace vegajet::ds41_iq1m
