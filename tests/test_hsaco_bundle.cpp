// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only qualification tests, synthesized in memory (no GPU, no ROCm, no code-object toolchain):
//  * core/hsaco_bundle: SHA-256 vectors, fail-closed manifest parsing/path sanitization, mirror digest+size
//    verification against a temp bundle root, strict AMDGPU ELF note (MessagePack) parsing and the gfx906
//    spill/VGPR/LDS/wavefront/target gates including malformed, truncated and conflicting metadata;
//  * core/gguf_arch_detect: the four GGUF families (dense GQA, pure MoE, hybrid GDN+MoE, MLA+MoE) from keys
//    and tensor patterns, plus negative cases that must be rejected rather than guessed.
#include "core/gguf_arch_detect.hpp"
#include "core/hsaco_bundle.hpp"
#include "core/grid_planner.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <string>
#include <vector>

using namespace vegajet;

namespace {

struct MpW {
    std::vector<uint8_t> b;
    void map(size_t n) {
        if (n < 16) {
            b.push_back(static_cast<uint8_t>(0x80u | n));
        } else {
            b.push_back(0xde);
            b.push_back(static_cast<uint8_t>(n >> 8));
            b.push_back(static_cast<uint8_t>(n));
        }
    }
    void arr(size_t n) {
        if (n < 16) {
            b.push_back(static_cast<uint8_t>(0x90u | n));
        } else {
            b.push_back(0xdc);
            b.push_back(static_cast<uint8_t>(n >> 8));
            b.push_back(static_cast<uint8_t>(n));
        }
    }
    void str(const std::string& s) {
        if (s.size() < 32) {
            b.push_back(static_cast<uint8_t>(0xa0u | s.size()));
        } else if (s.size() < 256) {
            b.push_back(0xd9);
            b.push_back(static_cast<uint8_t>(s.size()));
        } else {
            b.push_back(0xda);
            b.push_back(static_cast<uint8_t>(s.size() >> 8));
            b.push_back(static_cast<uint8_t>(s.size()));
        }
        b.insert(b.end(), s.begin(), s.end());
    }
    void u(uint64_t v) {
        if (v < 128) {
            b.push_back(static_cast<uint8_t>(v));
        } else if (v < 256) {
            b.push_back(0xcc);
            b.push_back(static_cast<uint8_t>(v));
        } else if (v < 65536) {
            b.push_back(0xcd);
            b.push_back(static_cast<uint8_t>(v >> 8));
            b.push_back(static_cast<uint8_t>(v));
        } else if (v <= 0xffffffffull) {
            b.push_back(0xce);
            for (int s = 24; s >= 0; s -= 8) b.push_back(static_cast<uint8_t>(v >> s));
        } else {
            b.push_back(0xcf);
            for (int s = 56; s >= 0; s -= 8) b.push_back(static_cast<uint8_t>(v >> s));
        }
    }
};

struct KernSpec {
    std::string name = "vj_kernel";
    bool emit_name = true;
    bool emit_symbol = true;
    bool emit_vgpr = true;
    bool duplicate_vgpr = false;
    std::string symbol{};  // default: name + ".kd"
    uint64_t vgpr = 32, sgpr = 24, lds = 0, priv = 0, kernarg = 272, wavefront = 64, max_wg = 256;
    enum class Args { Absent, Empty, Valid, Overlap, Swapped, Duplicate, Overflow, PastEnd, Incomplete, HiddenMissing, MisalignedHidden };
    Args args = Args::Absent;
};

std::vector<uint8_t> metadata(const std::vector<KernSpec>& kernels,
                              const std::string& target = "amdgcn-amd-amdhsa--gfx906", bool extra_key = true,
                              bool trailing_garbage = false) {
    MpW m;
    m.map(extra_key ? 3 : 2);
    m.str("amdhsa.target");
    m.str(target);
    m.str("amdhsa.kernels");
    m.arr(kernels.size());
    for (const auto& k : kernels) {
        const std::string symbol = k.symbol.empty() ? k.name + ".kd" : k.symbol;
        size_t fields = 6;  // sgpr, group, private, kernarg, wavefront, max_flat_workgroup_size
        if (k.emit_name) ++fields;
        if (k.emit_symbol) ++fields;
        if (k.emit_vgpr) fields += k.duplicate_vgpr ? 2 : 1;
        using A = KernSpec::Args;
        m.map(fields + (k.args != A::Absent));
        if (k.args != A::Absent) {
            m.str(".args");
            m.arr(k.args == A::Empty ? 0 : 5);
            if (k.args != A::Empty) {
                const auto arg = [&](uint64_t offset, uint64_t size, const char* kind) {
                    const bool dup = k.args == A::Duplicate && offset == 0;
                    const bool omit = (k.args == A::Incomplete && offset == 0) ||
                                      (k.args == A::HiddenMissing && offset == 24);
                    m.map(3 + dup - omit);
                    m.str(".offset"); m.u(offset);
                    if (dup) { m.str(".offset"); m.u(offset); }
                    if (!omit) { m.str(".size"); m.u(size); }
                    m.str(".value_kind"); m.str(kind);
                };
                arg(0, 8, "global_buffer");
                arg(k.args == A::Overlap ? 4 : k.args == A::Swapped ? 12 : 8, 4, "by_value");
                arg(k.args == A::Swapped ? 8 : 12, 4, "by_value");
                arg(16, 8, "global_buffer");
                arg(k.args == A::Overflow ? UINT64_MAX : k.args == A::PastEnd ? k.kernarg : k.args == A::MisalignedHidden ? 28 : 24,
                    8, "hidden_global_offset_x");
            }
        }
        if (k.emit_name) {
            m.str(".name");
            m.str(k.name);
        }
        if (k.emit_symbol) {
            m.str(".symbol");
            m.str(symbol);
        }
        if (k.emit_vgpr) {
            m.str(".vgpr_count");
            m.u(k.vgpr);
            if (k.duplicate_vgpr) {
                m.str(".vgpr_count");
                m.u(k.vgpr);
            }
        }
        m.str(".sgpr_count");
        m.u(k.sgpr);
        m.str(".group_segment_fixed_size");
        m.u(k.lds);
        m.str(".private_segment_fixed_size");
        m.u(k.priv);
        m.str(".kernarg_segment_size");
        m.u(k.kernarg);
        m.str(".wavefront_size");
        m.u(k.wavefront);
        m.str(".max_flat_workgroup_size");
        m.u(k.max_wg);
    }
    if (extra_key) {
        m.str("amdhsa.version");
        m.arr(2);
        m.u(1);
        m.u(2);
    }
    if (trailing_garbage) m.b.push_back(0xc0);  // nil after the top-level map
    return m.b;
}

std::vector<uint8_t> make_note(const std::vector<uint8_t>& desc, uint32_t type = 32,
                               const std::string& owner = "AMDGPU") {
    std::vector<uint8_t> note;
    auto u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) note.push_back(static_cast<uint8_t>(v >> (8 * i)));
    };
    const uint32_t namesz = static_cast<uint32_t>(owner.size() + 1);
    u32(namesz);
    u32(static_cast<uint32_t>(desc.size()));
    u32(type);
    note.insert(note.end(), owner.begin(), owner.end());
    note.push_back(0);
    while (note.size() % 4) note.push_back(0);
    note.insert(note.end(), desc.begin(), desc.end());
    while (note.size() % 4) note.push_back(0);
    return note;
}

struct BuiltElf {
    std::vector<uint8_t> bytes;
    std::vector<uint64_t> note_offsets;
};

BuiltElf make_elf(const std::vector<std::vector<uint8_t>>& notes, uint16_t machine = 224,
                  uint32_t eflags = 0x2fu) {
    BuiltElf elf;
    std::vector<uint8_t>& out = elf.bytes;
    out.assign(64, 0);
    const uint8_t ident[16] = {0x7f, 'E', 'L', 'F', 2, 1, 1};
    std::memcpy(out.data(), ident, sizeof(ident));
    auto w16 = [&](size_t at, uint16_t v) { std::memcpy(out.data() + at, &v, 2); };
    auto w32 = [&](size_t at, uint32_t v) { std::memcpy(out.data() + at, &v, 4); };
    auto w64 = [&](size_t at, uint64_t v) { std::memcpy(out.data() + at, &v, 8); };
    w16(16, 3);  // ET_DYN
    w16(18, machine);
    w32(20, 1);
    w32(48, eflags);
    w16(52, 64);
    w16(58, 64);
    w16(62, 0);
    for (const auto& note : notes) {
        while (out.size() % 4) out.push_back(0);
        elf.note_offsets.push_back(out.size());
        out.insert(out.end(), note.begin(), note.end());
    }
    while (out.size() % 8) out.push_back(0);
    const uint64_t shoff = out.size();
    const uint64_t shnum = 1 + notes.size();
    std::vector<uint8_t> sh(static_cast<size_t>(shnum) * 64, 0);
    for (size_t i = 0; i < notes.size(); ++i) {
        uint8_t* entry = sh.data() + (i + 1) * 64;
        const uint32_t type = 7;  // SHT_NOTE
        std::memcpy(entry + 4, &type, 4);
        const uint64_t off = elf.note_offsets[i];
        const uint64_t len = notes[i].size();
        std::memcpy(entry + 24, &off, 8);
        std::memcpy(entry + 32, &len, 8);
    }
    out.insert(out.end(), sh.begin(), sh.end());
    w64(40, shoff);
    w16(58, 64);
    w16(60, static_cast<uint16_t>(shnum));
    return elf;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

bool any_problem_contains(const std::vector<std::string>& problems, const std::string& needle) {
    for (const auto& p : problems)
        if (contains(p, needle)) return true;
    return false;
}

std::string sha_hex(const std::string& s) {
    return bundle::to_hex(bundle::sha256(reinterpret_cast<const uint8_t*>(s.data()), s.size()));
}

std::string base_name(const std::string& path) {
    const size_t slash = path.rfind('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

void add_tensor(vjtest::GgufWriter& w, const std::string& name) {
    w.tensor(name, {1}, 0, {0, 0, 0, 0});
}

void add_tensors(vjtest::GgufWriter& w, const std::string& prefix, std::initializer_list<const char*> suffixes) {
    for (const char* suffix : suffixes) add_tensor(w, prefix + suffix);
}

std::vector<uint8_t> test_elf_ok() {
    const std::vector<KernSpec> kernels = {KernSpec{"vj_gemv_a", true, true, true, false, "", 32, 24, 4096, 0, 272, 64, 256},
                                           KernSpec{"vj_gemv_b", true, true, true, false, "", 64, 24, 65536, 0, 272, 64, 256}};
    return make_elf({make_note(metadata(kernels))}).bytes;
}

// ---- synthetic GGUFs
std::vector<uint8_t> gguf_dense_gqa() {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "densegqa");
    w.kv_u32("densegqa.block_count", 2);
    w.kv_u32("densegqa.attention.head_count", 32);
    w.kv_u32("densegqa.attention.head_count_kv", 8);
    w.kv_u32("densegqa.feed_forward_length", 64);
    add_tensor(w, "token_embd.weight");
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        add_tensors(w, p, {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                           "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"});
    }
    return w.build();
}

std::vector<uint8_t> gguf_pure_moe() {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "moeonly");
    w.kv_u32("moeonly.block_count", 2);
    w.kv_u32("moeonly.attention.head_count", 32);
    w.kv_u32("moeonly.attention.head_count_kv", 8);
    w.kv_u32("moeonly.expert_count", 8);
    w.kv_u32("moeonly.expert_used_count", 2);
    w.kv_u32("moeonly.expert_feed_forward_length", 32);
    add_tensor(w, "token_embd.weight");
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        add_tensors(w, p, {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                           "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"});
    }
    return w.build();
}

std::vector<uint8_t> gguf_hybrid_gdn_moe() {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "hybrid");
    w.kv_u32("hybrid.block_count", 4);
    w.kv_u32("hybrid.attention.head_count", 32);
    w.kv_u32("hybrid.attention.head_count_kv", 8);
    w.kv_u32("hybrid.ssm.group_count", 4);
    w.kv_u32("hybrid.ssm.time_step_rank", 8);
    w.kv_u32("hybrid.ssm.state_size", 16);
    w.kv_u32("hybrid.ssm.inner_size", 64);
    w.kv_u32("hybrid.ssm.conv_kernel", 4);
    w.kv_u32("hybrid.expert_count", 8);
    w.kv_u32("hybrid.expert_used_count", 2);
    w.kv_u32("hybrid.expert_feed_forward_length", 32);
    w.kv_arr_i32("hybrid.attention.recurrent_layers", {1, 1, 1, 0});
    add_tensor(w, "token_embd.weight");
    const std::vector<std::string> moe = {"ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                          "ffn_down_exps.weight"};
    for (int L = 0; L < 4; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        if (L < 3) {
            add_tensors(w, p, {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_a", "ssm_conv1d.weight"});
        } else {
            add_tensors(w, p, {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"});
        }
        for (const auto& name : moe) add_tensor(w, p + name);
    }
    return w.build();
}

std::vector<uint8_t> gguf_mla_moe() {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "mlamoe");
    w.kv_u32("mlamoe.block_count", 2);
    w.kv_u32("mlamoe.attention.head_count", 32);
    w.kv_u32("mlamoe.attention.head_count_kv", 8);
    w.kv_u32("mlamoe.attention.kv_lora_rank", 64);
    w.kv_u32("mlamoe.rope.dimension_count", 16);
    w.kv_u32("mlamoe.attention.key_length", 32);
    w.kv_u32("mlamoe.attention.value_length", 16);
    w.kv_u32("mlamoe.attention.sliding_window", 128);
    w.kv_u32("mlamoe.expert_count", 8);
    w.kv_u32("mlamoe.expert_used_count", 2);
    w.kv_u32("mlamoe.expert_feed_forward_length", 32);
    w.kv_u32("mlamoe.moe_latent_size", 32);
    w.kv_arr_i32("mlamoe.attention.sliding_window_pattern", {0, 1});
    add_tensor(w, "token_embd.weight");
    const std::vector<std::string> moe = {"ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                          "ffn_down_exps.weight", "ffn_latent_down.weight", "ffn_latent_up.weight"};
    add_tensors(w, "blk.0.", {"attn_q.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_kv_b.weight",
                              "attn_output.weight"});
    add_tensors(w, "blk.1.", {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"});
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        for (const auto& name : moe) add_tensor(w, p + name);
    }
    return w.build();
}

arch::Detection detect_bytes(const std::vector<uint8_t>& bytes, const std::string& tag) {
    GgufFile f;
    VJ_CHECK(f.open(vjtest::write_temp(bytes, tag)));
    arch::Detection d;
    std::string err;
    const bool ok = arch::detect(f, d, &err);
    if (!ok) VJ_CHECK(!err.empty() && !d.ok() && !d.problems.empty());
    return d;
}

void expect_reject(const std::vector<uint8_t>& bytes, const std::string& tag) {
    GgufFile f;
    VJ_CHECK(f.open(vjtest::write_temp(bytes, tag)));
    arch::Detection d;
    std::string err;
    VJ_CHECK(!arch::detect(f, d, &err));
    VJ_CHECK(d.family == arch::Family::Unknown && !d.ok() && !d.problems.empty() && !err.empty());
}

} // namespace

int main() {
    // ---- SHA-256 known-answer vectors -------------------------------------------------------------
    VJ_CHECK(sha_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    VJ_CHECK(sha_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    VJ_CHECK(sha_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const std::string million(1000000, 'a');
    VJ_CHECK(sha_hex(million) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    bundle::Digest round{};
    VJ_CHECK(bundle::digest_from_hex("BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD", round));
    VJ_CHECK(bundle::to_hex(round) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    VJ_CHECK(!bundle::digest_from_hex("abc", round));

    // ---- manifest parsing and path sanitization ----------------------------------------------------
    const std::string hex = sha_hex("payload");
    bundle::Manifest manifest;
    std::string err;
    VJ_CHECK(bundle::parse_manifest("# comment\r\n\r\n" + hex + " 7 kernels/a.hsaco\r\n", manifest, &err));
    VJ_CHECK(manifest.entries.size() == 1 && manifest.entries[0].path == "kernels/a.hsaco" &&
             manifest.entries[0].size == 7 && manifest.entries[0].digest_hex == hex);
    VJ_CHECK(!bundle::parse_manifest(hex + " 7 /abs/a.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest(hex + " 7 ../a.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest(hex + " 7 a/./b.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest(hex + " 7 a//b.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest(hex + " 7 a\\b.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest(hex + " x a.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest(hex + " 7 a.hsaco extra\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest(hex + " 7 a.hsaco\n" + hex + " 7 a.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest("not-a-digest 7 a.hsaco\n", manifest, &err));
    VJ_CHECK(!bundle::parse_manifest("\n# only comments\n", manifest, &err));
    std::string sanitized;
    std::string why;
    VJ_CHECK(bundle::sanitize_relative_path("a/b/c.hsaco", sanitized, &why) && sanitized == "a/b/c.hsaco");
    VJ_CHECK(!bundle::sanitize_relative_path("a b.hsaco", sanitized, &why));

    // ---- positive code object ----------------------------------------------------------------------
    {
        const std::vector<KernSpec> kernels = {
            KernSpec{"vj_gemv_a", true, true, true, false, "", 32, 24, 4096, 0, 272, 64, 256},
            KernSpec{"vj_gemv_b", true, true, true, false, "", 64, 24, 65536, 0, 272, 64, 256}};
        const auto elf = make_elf({make_note(metadata(kernels))});
        const auto rep = bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size());
        VJ_CHECK(rep.ok && rep.target == "amdgcn-amd-amdhsa--gfx906" && rep.kernels.size() == 2);
        VJ_CHECK(rep.kernels[0].name == "vj_gemv_a" && rep.kernels[0].vgpr_count == 32 &&
                 rep.kernels[0].group_segment_fixed_size == 4096 && rep.kernels[0].private_segment_fixed_size == 0);
        VJ_CHECK(rep.kernels[1].within_budget && rep.kernels[1].group_segment_fixed_size == 65536);
        // gfx906 target ids may carry feature suffixes; .symbol alone is also accepted.
        KernSpec symbol_only{"vj_symbol_only"};
        symbol_only.emit_name = false;
        const auto elf_sym = make_elf(
            {make_note(metadata({symbol_only}, "amdgcn-amd-amdhsa--gfx906:xnack-:sramecc+"))});
        const auto rep_sym = bundle::inspect_code_object(elf_sym.bytes.data(), elf_sym.bytes.size());
        VJ_CHECK(rep_sym.ok && rep_sym.kernels.size() == 1 && rep_sym.kernels[0].name == "vj_symbol_only");
    }

    // ---- gfx906 budget gates -----------------------------------------------------------------------
    {
        KernSpec spill{"vj_spill"};
        spill.priv = 16;
        auto elf = make_elf({make_note(metadata({spill}))});
        auto rep = bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size());
        VJ_CHECK(!rep.ok && rep.error.empty() && any_problem_contains(rep.problems, "private_segment_fixed_size=16"));

        KernSpec vgpr{"vj_vgpr"};
        vgpr.vgpr = 65;
        elf = make_elf({make_note(metadata({vgpr}))});
        rep = bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size());
        VJ_CHECK(!rep.ok && any_problem_contains(rep.problems, "vgpr_count=65"));

        KernSpec lds{"vj_lds"};
        lds.lds = 65537;
        elf = make_elf({make_note(metadata({lds}))});
        rep = bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size());
        VJ_CHECK(!rep.ok && any_problem_contains(rep.problems, "LDS budget"));

        KernSpec wave{"vj_wave"};
        wave.wavefront = 32;
        elf = make_elf({make_note(metadata({wave}))});
        rep = bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size());
        VJ_CHECK(!rep.ok && any_problem_contains(rep.problems, "wavefront_size=32"));

        // A tightened budget is honoured (e.g. the 48-VGPR stream class).
        bundle::Gfx906Budget stream;
        stream.max_vgpr = 48;
        KernSpec sixtyfour{"vj_64"};
        sixtyfour.vgpr = 64;
        elf = make_elf({make_note(metadata({sixtyfour}))});
        rep = bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size(), stream);
        VJ_CHECK(!rep.ok && any_problem_contains(rep.problems, "budget 48"));
    }

    // ---- malformed / truncated / conflicting ELF and metadata --------------------------------------
    {
        const uint8_t junk[80] = {1, 2, 3, 4};
        VJ_CHECK(!bundle::inspect_code_object(junk, sizeof(junk)).ok);
        VJ_CHECK(!bundle::inspect_code_object(nullptr, 0).ok);

        auto elf = make_elf({make_note(metadata({KernSpec{}}))});
        auto truncated = elf;
        truncated.bytes.resize(truncated.bytes.size() / 2);
        VJ_CHECK(!bundle::inspect_code_object(truncated.bytes.data(), truncated.bytes.size()).ok);

        elf = make_elf({make_note(metadata({KernSpec{}}))}, 62);
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        elf = make_elf({make_note(metadata({KernSpec{}}))}, 224, 0x30u);
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        elf = make_elf({make_note(metadata({KernSpec{}}, "amdgcn-amd-amdhsa--gfx908"))});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        auto meta = metadata({KernSpec{}});
        meta.resize(meta.size() / 2);
        elf = make_elf({make_note(meta)});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        // Note descriptor size pointing past the note section.
        elf = make_elf({make_note(metadata({KernSpec{}}))});
        const uint64_t note_off = elf.note_offsets[0];
        const uint32_t bogus = 0xffffffu;
        std::memcpy(elf.bytes.data() + note_off + 4, &bogus, 4);
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        // Duplicate metadata note.
        const auto note = make_note(metadata({KernSpec{}}));
        elf = make_elf({note, note});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        // Wrong note owner name for NT_AMDGPU_METADATA.
        elf = make_elf({make_note(metadata({KernSpec{}}), 32, "AMDGPX")});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        // Duplicate kernel names.
        const KernSpec dup{"vj_dup"};
        elf = make_elf({make_note(metadata({dup, dup}))});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        // .name/.symbol disagreement.
        KernSpec mismatched{"vj_name"};
        mismatched.symbol = "vj_other.kd";
        elf = make_elf({make_note(metadata({mismatched}))});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        // Missing required field and duplicate field.
        KernSpec no_vgpr{"vj_no_vgpr"};
        no_vgpr.emit_vgpr = false;
        elf = make_elf({make_note(metadata({no_vgpr}))});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);
        KernSpec dup_field{"vj_dup_field"};
        dup_field.duplicate_vgpr = true;
        elf = make_elf({make_note(metadata({dup_field}))});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);

        using A = KernSpec::Args;
        using V = bundle::TriState;
        const auto inspect = [](A args) {
            KernSpec spec{"vj_abi"};
            spec.args = args;
            const auto obj = make_elf({make_note(metadata({spec}))});
            return bundle::inspect_code_object(obj.bytes.data(), obj.bytes.size());
        };
        for (auto args : {A::Overlap, A::Duplicate, A::Overflow, A::PastEnd}) VJ_CHECK(!inspect(args).ok);
        for (auto args : {A::Absent, A::Incomplete, A::HiddenMissing, A::Empty, A::Swapped, A::Valid, A::MisalignedHidden}) {
            const auto report = inspect(args);
            VJ_CHECK(report.ok && report.kernels.size() == 1);
            const auto verdict = bundle::compare_vm_explicit_args(report.kernels.at(0));
            VJ_CHECK(verdict == (args == A::Valid ? V::Pass : args == A::Empty || args == A::Swapped || args == A::MisalignedHidden ? V::Fail : V::Unknown));
        }
        auto kernel = inspect(A::Valid).kernels.at(0);
        // Callers can also supply decoded metadata directly, without the ELF parser's checks.
        auto empty_arg = kernel;
        empty_arg.args.back().size = 0;
        VJ_CHECK(bundle::compare_vm_explicit_args(empty_arg) == V::Fail);
        kernel.group_segment_fixed_size = 4096;
        bundle::LaunchRequest launch;
        launch.block[0] = 256;
        launch.dynamic_lds_bytes = 61440;
        const auto checked = bundle::check_launch_limits(kernel, launch);
        VJ_CHECK(checked.state == V::Pass && checked.total_lds_bytes == 65536);
        VJ_CHECK(planner::compute_gfx906_occupancy(kernel.vgpr_count, kernel.sgpr_count, checked.total_lds_bytes,
                                                  checked.workgroup_threads).resident_wgs_per_cu == 1);
        for (uint64_t bytes : {uint64_t(61441), UINT64_MAX}) {
            launch.dynamic_lds_bytes = bytes;
            VJ_CHECK(bundle::check_launch_limits(kernel, launch).state == V::Fail);
        }
        launch.dynamic_lds_bytes = 0;
        launch.has_dynamic_lds = false;
        VJ_CHECK(bundle::check_launch_limits(kernel, launch).state == V::Unknown);
        launch.has_dynamic_lds = true;
        for (uint64_t x : {uint64_t(0), uint64_t(257), UINT64_MAX}) {
            launch.block[0] = x;
            VJ_CHECK(bundle::check_launch_limits(kernel, launch).state == V::Fail);
        }
        launch.block[0] = 256;
        launch.grid[0] = UINT64_MAX;
        VJ_CHECK(bundle::check_launch_limits(kernel, launch).state == V::Fail);
        launch.grid[0] = 1;
        bundle::LaunchLimits wide;
        for (auto& limit : wide.max_block_dim) limit = UINT32_MAX;
        launch.block[0] = launch.block[1] = 1u << 22;
        launch.block[2] = 1u << 20;
        VJ_CHECK(bundle::check_launch_limits(kernel, launch, wide).state == V::Fail);
        launch.block[0] = 256;
        launch.block[1] = launch.block[2] = 1;
        kernel.has_max_flat_workgroup_size = false;
        VJ_CHECK(bundle::check_launch_limits(kernel, launch).state == V::Unknown);

        // Trailing bytes after the metadata map.
        elf = make_elf({make_note(metadata({KernSpec{}}, "amdgcn-amd-amdhsa--gfx906", true, true))});
        VJ_CHECK(!bundle::inspect_code_object(elf.bytes.data(), elf.bytes.size()).ok);
    }

    // ---- packet-level validation: explicit extent, grid units, hidden known/unknown, generic layouts -----
    {
        using V = bundle::TriState;
        using U = bundle::HiddenUse;
        const auto mkarg = [](const char* kind, uint64_t off, uint64_t size) {
            bundle::KernelArg a;
            a.name = kind;
            a.value_kind = kind;
            a.offset = off;
            a.size = size;
            a.has_name = a.has_offset = a.has_size = a.has_value_kind = true;
            const std::string k = kind;
            a.cls = k.rfind("hidden_", 0) == 0 ? bundle::ArgClass::Hidden : bundle::ArgClass::Explicit;
            return a;
        };
        const auto mkkernel = [](std::vector<bundle::KernelArg> args, uint32_t segment) {
            bundle::KernelInfo k;
            k.name = "fixture";
            k.has_args = true;
            k.args = std::move(args);
            k.kernarg_segment_size = segment;
            k.has_max_flat_workgroup_size = true;
            k.max_flat_workgroup_size = 256;
            return k;
        };
        const auto state = [](const bundle::KernelInfo& k, const bundle::ExplicitLayout& l, const bundle::KernargPacket& p) {
            return bundle::validate_kernarg_packet(k, l, p);
        };
        const auto has = [](const std::vector<std::string>& v, const char* needle) {
            for (const auto& m : v) if (m.find(needle) != std::string::npos) return true;
            return false;
        };

        // The VM helpers mirror the engine contract (offsets 0/8/12/16, widths 8/4/4/8, 32-byte packet).
        const auto vm_layout = bundle::vm_explicit_layout();
        VJ_CHECK(vm_layout.size() == 4);
        for (size_t i = 0; i < 4; ++i)
            VJ_CHECK(vm_layout[i].offset == bundle::kVmExplicitArgs[i].offset &&
                     vm_layout[i].size == bundle::kVmExplicitArgs[i].size &&
                     vm_layout[i].value_kind == bundle::kVmExplicitArgs[i].value_kind);
        const auto vm_packet = bundle::vm_kernarg_packet();
        VJ_CHECK(vm_packet.has_extent && vm_packet.extent_bytes == 32 && vm_packet.hidden_default == U::Unknown);

        // Direct VM kernel: 4 explicit args then hidden fields; the 32-byte packet only covers 24..32.
        const auto vm_args = [&] {
            return std::vector<bundle::KernelArg>{
                mkarg("global_buffer", 0, 8), mkarg("by_value", 8, 4), mkarg("by_value", 12, 4),
                mkarg("global_buffer", 16, 8), mkarg("hidden_block_count_x", 24, 4),
                mkarg("hidden_block_count_y", 28, 4), mkarg("hidden_block_count_z", 32, 4),
                mkarg("hidden_group_size_x", 36, 2), mkarg("hidden_grid_dims", 64, 2)};
        };
        const auto vm = mkkernel(vm_args(), 72);
        // Hidden fields past the packet with unstated use: Unknown, never Pass.
        auto r = state(vm, vm_layout, vm_packet);
        VJ_CHECK(r.state == V::Unknown && r.failures.empty() && has(r.unknowns, "hidden_block_count_z"));
        VJ_CHECK(has(r.unknowns, "hidden_grid_dims"));
        // The in-packet hidden fields (24..32) must not be reported.
        VJ_CHECK(!has(r.unknowns, "hidden_block_count_x") && !has(r.unknowns, "hidden_block_count_y"));
        // Caller proves the beyond-packet fields are unread: Pass. A field named Used: Fail.
        auto known = vm_packet;
        known.hidden_default = U::Unused;
        VJ_CHECK(state(vm, vm_layout, known).state == V::Pass);
        known.hidden.push_back({"hidden_block_count_z", U::Used});
        r = state(vm, vm_layout, known);
        VJ_CHECK(r.state == V::Fail && has(r.failures, "hidden_block_count_z"));
        // A hidden field straddling the extent (3..4 bytes in) is beyond it too.
        known = vm_packet;
        known.extent_bytes = 34;
        known.hidden_default = U::Used;
        r = state(vm, vm_layout, known);
        VJ_CHECK(r.state == V::Fail && has(r.failures, "hidden_block_count_z"));
        // Larger packet covers everything it reaches; only the far field stays unstated.
        known = vm_packet;
        known.extent_bytes = 48;
        r = state(vm, vm_layout, known);
        VJ_CHECK(r.state == V::Unknown && has(r.unknowns, "hidden_grid_dims") && !has(r.unknowns, "hidden_block_count_z"));
        known.extent_bytes = 72;
        VJ_CHECK(state(vm, vm_layout, known).state == V::Pass);
        // Unknown extent: cannot rule out truncation.
        known = vm_packet;
        known.has_extent = false;
        r = state(vm, vm_layout, known);
        VJ_CHECK(r.state == V::Unknown && has(r.unknowns, "extent"));
        // Missing .args and wrong VM shape.
        auto noargs = vm;
        noargs.has_args = false;
        VJ_CHECK(state(noargs, vm_layout, vm_packet).state == V::Unknown);
        auto swapped = vm_args();
        swapped[1].offset = 12;
        swapped[2].offset = 8;
        VJ_CHECK(state(mkkernel(swapped, 72), vm_layout, known).state == V::Fail);

        // Truncated packets: explicit args beyond the supplied extent, and a zero extent.
        for (uint64_t extent : {uint64_t(1), uint64_t(16), uint64_t(23)}) {
            auto p = vm_packet;
            p.extent_bytes = extent;
            p.hidden_default = U::Unused;
            r = state(vm, vm_layout, p);
            VJ_CHECK(r.state == V::Fail && has(r.failures, "beyond"));
        }
        auto zero_extent = vm_packet;
        zero_extent.extent_bytes = 0;
        VJ_CHECK(state(vm, vm_layout, zero_extent).state == V::Fail);
        auto exact = vm_packet;  // exactly the 24 explicit bytes
        exact.extent_bytes = 24;
        exact.hidden_default = U::Unused;
        VJ_CHECK(state(vm, vm_layout, exact).state == V::Pass);
        // Oversupplied extent (bigger than the segment) is harmless.
        exact.extent_bytes = 4096;
        VJ_CHECK(state(vm, vm_layout, exact).state == V::Pass);

        // Generic fixture: caller layout {ptr@0, ptr@8, u32@16, u32@20, 16B struct@24}, hidden offset at 40.
        const bundle::ExplicitLayout gen = {{0, 8, "global_buffer"}, {8, 8, "global_buffer"}, {16, 4, "by_value"},
                                            {20, 4, "by_value"}, {24, 16, "by_value"}};
        const auto gen_args = [&] {
            return std::vector<bundle::KernelArg>{mkarg("global_buffer", 0, 8), mkarg("global_buffer", 8, 8),
                                                  mkarg("by_value", 16, 4), mkarg("by_value", 20, 4),
                                                  mkarg("by_value", 24, 16), mkarg("hidden_global_offset_x", 40, 8)};
        };
        const auto gk = mkkernel(gen_args(), 64);
        bundle::KernargPacket gp;
        gp.has_extent = true;
        gp.extent_bytes = 48;
        VJ_CHECK(state(gk, gen, gp).state == V::Pass);
        gp.extent_bytes = 40;  // hidden field beyond, use unstated
        VJ_CHECK(state(gk, gen, gp).state == V::Unknown);
        gp.hidden.push_back({"hidden_global_offset_x", U::Unused});
        VJ_CHECK(state(gk, gen, gp).state == V::Pass);
        gp.extent_bytes = 39;  // truncates the explicit 16-byte struct
        VJ_CHECK(state(gk, gen, gp).state == V::Fail);
        gp.extent_bytes = 48;
        // VM layout against the generic kernel is a definite mismatch; empty layout too.
        VJ_CHECK(state(gk, vm_layout, gp).state == V::Fail);
        VJ_CHECK(state(gk, {}, gp).state == V::Fail);
        // A kernel without explicit args matches an empty layout.
        VJ_CHECK(state(mkkernel({mkarg("hidden_global_offset_x", 0, 8)}, 8), {}, gp).state == V::Pass);
        // Wrong kind / width at the right slot.
        auto bad = gen_args();
        bad[2].value_kind = "global_buffer";
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);
        bad = gen_args();
        bad[4].size = 8;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);
        // Surplus explicit arg.
        bad = gen_args();
        bad.push_back(mkarg("by_value", 48, 4));
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);

        // Overlap: in the caller layout and in directly supplied (unparsed) kernel args.
        VJ_CHECK(state(gk, {{0, 8, "global_buffer"}, {4, 8, "global_buffer"}}, gp).state == V::Fail);
        bad = gen_args();
        bad[3].offset = 18;  // overlaps u32@16
        r = state(mkkernel(bad, 64), gen, gp);
        VJ_CHECK(r.state == V::Fail && has(r.failures, "overlap"));
        bad = gen_args();
        bad[5].offset = 36;  // hidden overlaps the 16-byte struct
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);

        // Zero sizes (layout and arg).
        VJ_CHECK(state(gk, {{0, 0, "global_buffer"}}, gp).state == V::Fail);
        bad = gen_args();
        bad[5].size = 0;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);

        // Unaligned: layout slot, explicit arg, hidden arg.
        VJ_CHECK(state(gk, {{4, 8, "global_buffer"}}, gp).state == V::Fail);
        bad = gen_args();
        bad[3].offset = 22;
        bad[3].size = 4;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);
        bad = gen_args();
        bad[5].offset = 44;
        r = state(mkkernel(bad, 64), gen, gp);
        VJ_CHECK(r.state == V::Fail && has(r.failures, "aligned"));

        // Overflow: layout offset+size, arg offset+size, arg past kernarg_segment_size.
        VJ_CHECK(state(gk, {{UINT64_MAX - 3, 8, "by_value"}}, gp).state == V::Fail);
        bad = gen_args();
        bad[5].offset = UINT64_MAX - 3;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);
        bad = gen_args();
        bad[5].offset = 64;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);
        auto huge = gp;
        huge.extent_bytes = UINT64_MAX;
        VJ_CHECK(state(gk, gen, huge).state == V::Pass);

        // Unknown: missing value_kind / offset / size must not pass, and must not override a definite Fail.
        bad = gen_args();
        bad[5].has_offset = false;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Unknown);
        bad = gen_args();
        bad[5].has_size = false;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Unknown);
        bad = gen_args();
        bad[5].has_value_kind = false;
        bad[5].value_kind.clear();
        bad[5].cls = bundle::ArgClass::Unknown;
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Unknown);
        bad = gen_args();
        bad[5].cls = bundle::ArgClass::Unknown;  // unrecognised kind
        bad[5].value_kind = "future_kind";
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Unknown);
        bad[5].offset = 44;  // plus a definite misalignment
        VJ_CHECK(state(mkkernel(bad, 64), gen, gp).state == V::Fail);

        // ---- launch units ----------------------------------------------------------------------------
        auto kernel = mkkernel(vm_args(), 72);
        kernel.group_segment_fixed_size = 1024;
        bundle::PacketLaunch pl;
        pl.block[0] = 256;
        // VM engine passes work-items = workgroups * 256.
        pl.units = bundle::GridUnits::WorkItems;
        pl.grid[0] = 256 * 100;
        pl.has_expected_workgroups = true;
        pl.expected_workgroups[0] = 100;
        auto lc = bundle::check_packet_launch(kernel, pl);
        VJ_CHECK(lc.state == V::Pass && lc.workgroups_known && lc.workgroups[0] == 100 && lc.workgroups[1] == 1 &&
                 lc.workgroups[2] == 1 && lc.workgroup_threads == 256 && lc.total_lds_bytes == 1024);
        // Same numbers reinterpreted as workgroups: the cross-check catches the unit mixup.
        auto mix = pl;
        mix.units = bundle::GridUnits::Workgroups;
        lc = bundle::check_packet_launch(kernel, mix);
        VJ_CHECK(lc.state == V::Fail && lc.workgroups[0] == 25600);
        // Workgroups input with the matching count.
        mix.grid[0] = 100;
        VJ_CHECK(bundle::check_packet_launch(kernel, mix).state == V::Pass);
        // Unstated units: Unknown, not guessed; but a block/LDS violation is still Fail.
        auto unk = pl;
        unk.units = bundle::GridUnits::Unknown;
        lc = bundle::check_packet_launch(kernel, unk);
        VJ_CHECK(lc.state == V::Unknown && !lc.workgroups_known);
        unk.block[0] = 512;
        VJ_CHECK(bundle::check_packet_launch(kernel, unk).state == V::Fail);
        // Unaligned work-item grid, zero grid/block, overflow.
        auto bad_launch = pl;
        bad_launch.grid[0] = 256 * 100 + 1;
        bad_launch.has_expected_workgroups = false;
        VJ_CHECK(bundle::check_packet_launch(kernel, bad_launch).state == V::Fail);
        bad_launch.grid[0] = 0;
        VJ_CHECK(bundle::check_packet_launch(kernel, bad_launch).state == V::Fail);
        bad_launch.grid[0] = 256;
        bad_launch.block[0] = 0;
        VJ_CHECK(bundle::check_packet_launch(kernel, bad_launch).state == V::Fail);
        bad_launch.block[0] = 256;
        bad_launch.grid[0] = UINT64_MAX;
        VJ_CHECK(bundle::check_packet_launch(kernel, bad_launch).state == V::Fail);
        bad_launch.units = bundle::GridUnits::Workgroups;
        VJ_CHECK(bundle::check_packet_launch(kernel, bad_launch).state == V::Fail);
        // 3-D work-item grid divides per dimension.
        auto d3 = pl;
        d3.has_expected_workgroups = false;
        d3.block[0] = 16;
        d3.block[1] = 16;
        d3.grid[0] = 64;
        d3.grid[1] = 48;
        d3.grid[2] = 5;
        lc = bundle::check_packet_launch(kernel, d3);
        VJ_CHECK(lc.state == V::Pass && lc.workgroups[0] == 4 && lc.workgroups[1] == 3 && lc.workgroups[2] == 5);
        d3.grid[1] = 40;  // 40 % 16 != 0
        VJ_CHECK(bundle::check_packet_launch(kernel, d3).state == V::Fail);
        // Unknown LDS and missing max_flat_workgroup_size propagate as Unknown.
        auto nolds = pl;
        nolds.has_dynamic_lds = false;
        VJ_CHECK(bundle::check_packet_launch(kernel, nolds).state == V::Unknown);
        auto noflat = kernel;
        noflat.has_max_flat_workgroup_size = false;
        VJ_CHECK(bundle::check_packet_launch(noflat, pl).state == V::Unknown);
        // LDS over the limit and a custom workgroup cap still apply.
        auto big = pl;
        big.dynamic_lds_bytes = 65536;
        VJ_CHECK(bundle::check_packet_launch(kernel, big).state == V::Fail);
        // Grid cap is on work-items: 2^24 workgroups of 256 overflow 32-bit dispatch size.
        auto wide = pl;
        wide.units = bundle::GridUnits::Workgroups;
        wide.grid[0] = 1ull << 24;
        wide.has_expected_workgroups = false;
        VJ_CHECK(bundle::check_packet_launch(kernel, wide).state == V::Fail);
    }

    // ---- bundle verification against a temp root ---------------------------------------------------
    {
        const auto elf = test_elf_ok();
        const auto digest = bundle::sha256(elf.data(), elf.size());
        const std::string hex = bundle::to_hex(digest);
        const std::string path = vjtest::write_temp(elf, "hsaco_bundle_ok");
        const std::string name = base_name(path);
        const std::string root = std::filesystem::path(path).parent_path().string();
        const std::string manifest_text =
            "# release bundle\n" + hex + " " + std::to_string(elf.size()) + " " + name + "\n";
        bundle::Manifest parsed;
        std::string manifest_err;
        VJ_CHECK(bundle::parse_manifest(manifest_text, parsed, &manifest_err));
        bundle::BundleReport report;
        std::string verify_err;
        VJ_CHECK(bundle::verify_bundle(parsed, root, report, &verify_err));
        VJ_CHECK(report.ok && report.files.size() == 1 && report.files[0].ok && report.files[0].digest_ok &&
                 report.files[0].size_ok && report.files[0].code.ok);
        VJ_CHECK(report.files[0].digest_hex == hex);

        // The file APIs load the same content from disk.
        const std::vector<uint8_t> manifest_bytes(manifest_text.begin(), manifest_text.end());
        const std::string manifest_path = vjtest::write_temp(manifest_bytes, "hsaco_bundle_manifest");
        bundle::Manifest loaded;
        VJ_CHECK(bundle::load_manifest(manifest_path, loaded, &manifest_err));
        bundle::BundleReport loaded_report;
        VJ_CHECK(bundle::verify_bundle(loaded, root, loaded_report, &verify_err) && loaded_report.ok);
        const auto file_rep = bundle::inspect_code_object_file(path);
        VJ_CHECK(file_rep.ok && file_rep.kernels.size() == 2);

        // Manifest digests are case-insensitive on input and normalized to lowercase.
        std::string upper = hex;
        for (char& c : upper)
            if (c >= 'a' && c <= 'f') c = static_cast<char>(c - 'a' + 'A');
        bundle::Manifest upper_manifest;
        VJ_CHECK(bundle::parse_manifest(upper + " " + std::to_string(elf.size()) + " " + name + "\n", upper_manifest,
                                        &manifest_err));
        VJ_CHECK(upper_manifest.entries.size() == 1 && upper_manifest.entries[0].digest_hex == hex);

        // Digest mismatch: one changed byte in a copy of the same code object.
        std::vector<uint8_t> corrupt = elf;
        corrupt[corrupt.size() / 2] ^= 0x5au;
        const std::string corrupt_path = vjtest::write_temp(corrupt, "hsaco_bundle_corrupt");
        bundle::Manifest bad_digest;
        VJ_CHECK(bundle::parse_manifest(hex + " " + std::to_string(corrupt.size()) + " " +
                                            base_name(corrupt_path) + "\n",
                                        bad_digest, &manifest_err));
        report = bundle::BundleReport{};
        VJ_CHECK(!bundle::verify_bundle(bad_digest, root, report, &verify_err));
        VJ_CHECK(!report.ok && report.files.size() == 1 && !report.files[0].digest_ok);

        // Size mismatch with a matching digest line for the real file.
        bundle::Manifest bad_size;
        VJ_CHECK(bundle::parse_manifest(hex + " " + std::to_string(elf.size() + 1) + " " + name + "\n", bad_size,
                                        &manifest_err));
        report = bundle::BundleReport{};
        VJ_CHECK(!bundle::verify_bundle(bad_size, root, report, &verify_err));
        VJ_CHECK(!report.ok && !report.files[0].size_ok);

        // Missing file.
        bundle::Manifest missing;
        VJ_CHECK(bundle::parse_manifest(hex + " 7 vegajet_bundle_missing_file.hsaco\n", missing, &manifest_err));
        report = bundle::BundleReport{};
        VJ_CHECK(!bundle::verify_bundle(missing, root, report, &verify_err));
        VJ_CHECK(!report.ok && report.files.size() == 1 && !report.files[0].present);
    }

    // ---- GGUF families: four positives -------------------------------------------------------------
    {
        const auto dense = detect_bytes(gguf_dense_gqa(), "gguf_dense_gqa");
        VJ_CHECK(dense.ok() && dense.family == arch::Family::DenseGqa);
        VJ_CHECK(dense.gqa_layers == 2 && dense.mla_layers == 0 && dense.moe_ffn_layers == 0 &&
                 dense.dense_ffn_layers == 2);
        VJ_CHECK(std::string(arch::family_name(dense.family)) == "dense-gqa");

        const auto moe = detect_bytes(gguf_pure_moe(), "gguf_pure_moe");
        VJ_CHECK(moe.ok() && moe.family == arch::Family::PureMoe);
        VJ_CHECK(moe.moe_ffn_layers == 2 && moe.n_experts == 8 && moe.top_k == 2);

        const auto hybrid = detect_bytes(gguf_hybrid_gdn_moe(), "gguf_hybrid_gdn_moe");
        VJ_CHECK(hybrid.ok() && hybrid.family == arch::Family::HybridGdnMoe);
        VJ_CHECK(hybrid.gdn_layers == 3 && hybrid.gqa_layers == 1 && hybrid.moe_ffn_layers == 4);

        const auto mla = detect_bytes(gguf_mla_moe(), "gguf_mla_moe");
        VJ_CHECK(mla.ok() && mla.family == arch::Family::MlaMoe);
        VJ_CHECK(mla.mla_layers == 1 && mla.swa_layers == 1 && mla.moe_ffn_layers == 2);

        // detect_file() opens the GGUF itself.
        const std::string path = vjtest::write_temp(gguf_dense_gqa(), "gguf_dense_file");
        arch::Detection from_file;
        std::string file_err;
        VJ_CHECK(arch::detect_file(path, from_file, &file_err) && from_file.family == arch::Family::DenseGqa);
    }

    // ---- GGUF families: negatives ------------------------------------------------------------------
    {
        // No general.architecture at all.
        {
            vjtest::GgufWriter w;
            add_tensor(w, "token_embd.weight");
            expect_reject(w.build(), "gguf_no_arch");
        }
        // expert_count present but no expert tensors.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 1);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_u32("bad.expert_count", 4);
            w.kv_u32("bad.expert_used_count", 2);
            add_tensor(w, "token_embd.weight");
            add_tensors(w, "blk.0.", {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                      "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"});
            expect_reject(w.build(), "gguf_expert_meta_only");
        }
        // Expert tensors without expert_count.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 1);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            add_tensor(w, "token_embd.weight");
            add_tensors(w, "blk.0.", {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                      "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                      "ffn_down_exps.weight"});
            expect_reject(w.build(), "gguf_expert_tensors_only");
        }
        // GDN tensors without ssm.* metadata.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 1);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_u32("bad.expert_count", 4);
            w.kv_u32("bad.expert_used_count", 2);
            add_tensor(w, "token_embd.weight");
            add_tensors(w, "blk.0.", {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_a",
                                      "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                      "ffn_down_exps.weight"});
            expect_reject(w.build(), "gguf_gdn_no_ssm_keys");
        }
        // attention.kv_lora_rank without MLA tensors.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 1);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_u32("bad.attention.kv_lora_rank", 16);
            w.kv_u32("bad.rope.dimension_count", 8);
            add_tensor(w, "token_embd.weight");
            add_tensors(w, "blk.0.", {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                      "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"});
            expect_reject(w.build(), "gguf_kv_lora_without_mla");
        }
        // MLA tensors without attention.kv_lora_rank.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 1);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_u32("bad.expert_count", 4);
            w.kv_u32("bad.expert_used_count", 2);
            add_tensor(w, "token_embd.weight");
            add_tensors(w, "blk.0.", {"attn_q.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight",
                                      "attn_kv_b.weight", "attn_output.weight", "ffn_gate_inp.weight",
                                      "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"});
            expect_reject(w.build(), "gguf_mla_without_kv_lora");
        }
        // recurrent_layers disagrees with the tensor layout.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 2);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_arr_i32("bad.attention.recurrent_layers", {1, 0});
            add_tensor(w, "token_embd.weight");
            for (int L = 0; L < 2; ++L) {
                const std::string p = "blk." + std::to_string(L) + ".";
                add_tensors(w, p, {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                   "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"});
            }
            expect_reject(w.build(), "gguf_recurrent_mismatch");
        }
        // Dense and expert FFN tensors in one block.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 1);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_u32("bad.expert_count", 4);
            w.kv_u32("bad.expert_used_count", 2);
            add_tensor(w, "token_embd.weight");
            add_tensors(w, "blk.0.", {"attn_q.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                      "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"});
            expect_reject(w.build(), "gguf_mixed_ffn");
        }
        // GDN with dense FFN only (no routed experts) is not one of the four families.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 2);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_u32("bad.ssm.group_count", 2);
            w.kv_u32("bad.ssm.time_step_rank", 4);
            w.kv_u32("bad.ssm.state_size", 8);
            w.kv_u32("bad.ssm.inner_size", 16);
            w.kv_u32("bad.ssm.conv_kernel", 4);
            w.kv_arr_i32("bad.attention.recurrent_layers", {1, 1});
            add_tensor(w, "token_embd.weight");
            for (int L = 0; L < 2; ++L) {
                const std::string p = "blk." + std::to_string(L) + ".";
                add_tensors(w, p, {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight", "ssm_a",
                                   "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"});
            }
            expect_reject(w.build(), "gguf_gdn_dense_only");
        }
        // GDN and MLA tensors in the same block.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.block_count", 1);
            w.kv_u32("bad.attention.head_count", 8);
            w.kv_u32("bad.attention.head_count_kv", 2);
            w.kv_u32("bad.ssm.group_count", 2);
            w.kv_u32("bad.attention.kv_lora_rank", 16);
            w.kv_u32("bad.rope.dimension_count", 8);
            w.kv_u32("bad.expert_count", 4);
            w.kv_u32("bad.expert_used_count", 2);
            add_tensor(w, "token_embd.weight");
            add_tensors(w, "blk.0.", {"attn_qkv.weight", "ssm_a", "attn_kv_a_mqa.weight",
                                      "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                      "ffn_down_exps.weight"});
            expect_reject(w.build(), "gguf_gdn_mla_mix");
        }
        // Missing block_count.
        {
            vjtest::GgufWriter w;
            w.kv_str("general.architecture", "bad");
            w.kv_u32("bad.attention.head_count", 8);
            add_tensor(w, "token_embd.weight");
            expect_reject(w.build(), "gguf_no_blocks");
        }
    }

    std::printf("[PASS] hsaco bundle digest/ELF gates + four GGUF families with malformed and conflicting "
                "metadata rejected\n");
    return 0;
}
