// SPDX-License-Identifier: AGPL-3.0-only
// Included by the ledger. Real TP3 binding and packet expansion, sparse shape
// carrier only: no external checkpoint, device, model arithmetic or 90 GiB upload.
Schedule giga_schedule() {
    constexpr unsigned widths[] = {136, 96,  96,  104, 96,  96,  96,  120, 120, 120, 96,  104, 96,  104,
                                   104, 224, 104, 104, 120, 200, 120, 128, 144, 192, 144, 208, 216, 224,
                                   224, 224, 224, 224, 224, 224, 216, 144, 192, 192, 224, 224};
    Schedule giga{};
    static_assert(std::size(widths) == giga.size());
    CHECK(std::accumulate(std::begin(widths), std::end(widths), 0u) == 6248);
    for (size_t i = 0; i < giga.size(); ++i)
        giga[i] = {widths[i], 96};
    return giga;
}

// Same ragged Q3 shape as test_ds41_ragged_experts, not a checkpoint.
Schedule recipe_e_schedule() {
    Schedule plan{};
    plan.fill({136, 0});
    plan[19].n = 160;
    plan[23].n = 152;
    for (auto i : {5, 7, 20, 21}) plan[i].n = 144;
    plan[39].n = 112;
    for (auto i : {1, 2, 38}) plan[i].n = 120;
    return plan;
}

void giga_fixture(bringup::Result& r, const Schedule& schedule) {
    using F = quant::NativeFormat;
    constexpr auto bf16 = uint32_t(quant::DiskQuantType::BF16), fp8 = uint32_t(quant::DiskQuantType::F8_E4M3);
    auto& s = r.spec;
    s = ds41_plan_test::fixture();
    s.toggles = vmplan::ds41_toggles_from_env();
    s.cfg.n_mtp_layers = 3;
    s.cfg.dspark_block_size = 5;
    s.cfg.window_size = 128;
    s.cfg.rope_theta = 10000;
    s.cfg.rope_factor = 16;
    s.cfg.original_seq_len = 65536;
    s.cfg.beta_fast = 32;
    s.cfg.beta_slow = 1;
    s.cfg.compress_rope_theta = 160000;
    s.cfg.swiglu_limit = 10;
    s.cfg.route_scale = 1.5;
    s.mtp_top_k = 3;
    s.mtp_n_experts = 44;
    s.dspark_markov_rank = 256;
    s.dspark_noise_token_id = 128799;
    s.dspark_target_layer_ids = {37, 38, 39};
    s.idx_heads = 32;
    s.idx_dim = 128;
    s.idx_topk = 512;
    s.cand_block_size = 8;
    s.cand_topk_blocks = 2048;
    s.candidate_source = 20;
    s.cfg.kv_source_layers = {2, 8, 14, 20};
    s.cfg.index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36};
    auto& d = r.dims;
    d.n_layers = 40;
    d.nextn_layers = 3;
    d.d_model = s.hidden;
    d.vocab = s.vocab;
    d.n_q_heads = s.heads;
    d.n_kv_heads = 1;
    d.swa_window = 128;
    d.head_dim = d.kv_lora = d.v_head_dim = 512;
    d.q_lora = 1280;
    d.qk_rope = d.rope_dims = 64;
    d.qk_nope = 448;
    d.hc_streams = 4;
    d.hc_rank = 24;
    d.expert_ff = d.shared_ff = 2304;
    d.n_experts = 384;
    d.top_k = 6;
    d.rms_eps = 1e-20f;
    d.idx_heads = 32;
    d.idx_dim = 128;
    d.idx_top_k = 512;
    auto& man = r.manifest;
    man.arch = "deepseek_v4";
    man.n_layer = 40;
    man.n_embd = 5120;
    man.prune.src_experts = 384;
    man.prune.kept_experts = 0;
    for (const auto& layer : schedule) man.prune.kept_experts = std::max<unsigned>(man.prune.kept_experts, layer.n);
    man.data_shards = {"sparse.vjdata"};
    std::map<std::string, mf::FormatTotal> totals;
    constexpr uint32_t t3 = mf::VJ_FMT_FITQ_T3, w4 = uint32_t(F::VJ_Q4_DOT8), w3 = uint32_t(F::VJ_Q3_DOT8);
    const auto add = [&](std::string name, Bytes rows, Bytes cols, uint32_t type,
                         uint32_t fmt = mf::kIndexVerbatimFormat) {
        CHECK(!name.empty());
        mf::IndexEntry e;
        e.name = name;
        e.rows = rows;
        e.cols = cols;
        e.offset = r.index.data_bytes;
        e.drafter = name.rfind("mtp.", 0) == 0;
        e.disk_type = type;
        e.format = fmt;
        e.converted = fmt != mf::kIndexVerbatimFormat;
        if (fmt == t3) {
            e.group = mf::kFitqSigned128;
            e.bytes = mf::fitq_t3_bytes(rows, cols);
            std::memcpy(&e.disk_type, &mf::kFitqT3Unit, 4);
        } else if (fmt == w3) {
            e.group = 64;
            e.bytes = rows * cols * 14 / 32 + 16;
        } else if (fmt == w4) {
            e.group = 32;
            e.bytes = rows * cols * 18 / 32;
        } else
            e.bytes = rows * cols * (type == 0 ? 4 : type == bf16 ? 2 : 1);
        const std::string format = fmt == t3     ? mf::fitq_name(fmt)
                                   : e.converted ? quant::native_format_name(F(fmt))
                                                 : "verbatim";
        auto& f = totals[format];
        f.format = format;
        f.group = e.group;
        ++f.tensors;
        f.bytes += e.bytes;
        r.index.entries.push_back(e);
        r.index.data_bytes += e.bytes;
    };
    s.global["/token_embd.weight"] = {s.vocab, s.hidden, 0, "BF16"};
    add("embed.weight", s.vocab, s.hidden, bf16);
    add("head.weight", s.vocab, s.hidden, 0, w4);
    add("norm.weight", 5120, 1, 0);
    for (int i = 0; i < 3; ++i) {
        auto l = s.layers.front();
        l.id = i;
        l.mtp = true;
        s.layers.push_back(l);
        s.selection_mtp.push_back(i);
    }
    for (auto& l : s.layers) {
        const unsigned n = l.mtp ? 44 : schedule.at(l.id).n;
        const std::string scope = (l.mtp ? "mtp." : "layers.") + std::to_string(l.id) + ".";
        if (!l.mtp) {
            l.fitq_format = schedule.at(l.id).codec();
            l.fitq_signed = l.fitq_format == t3;
            l.packed_router_rows = n;
            man.prune.layers.push_back({unsigned(l.id), std::vector<uint32_t>(n)});
            std::iota(man.prune.layers.back().ids.begin(), man.prune.layers.back().ids.end(), 0);
            l.ratio = l.id < 2 ? 0 : l.id < 20 ? 2 : 1;
            l.kv_source = ::ds41::guards::contains(s.cfg.kv_source_layers, l.id);
            l.index_source = ::ds41::guards::contains(s.cfg.index_source_layers, l.id);
            if (l.kv_source) {
                l.t["attn_comp_kv.weight"] = {512, 5120, 0, "BF16"};
                if (l.ratio == 2) l.t["attn_comp_gate.weight"] = l.t["attn_comp_kv.weight"];
                l.t["attn_comp_norm.weight"] = {512, 1, 0, "F32"};
                l.t["indexer.attn_k.weight"] = {128, 512, 0, "BF16"};
                l.t["indexer.k_norm.weight"] = {128, 1, 0, "F32"};
            }
            if (l.index_source) {
                l.t["indexer.attn_q_b.weight"] = {4096, 1280, 0, "F8_E4M3"};
                l.t["indexer.proj.weight"] = {32, 5120, 0, "BF16"};
            }
        } else if (l.id == 0) {
            l.t["mtp_main_proj.weight"] = {5120, 15360, 0, "F8_E4M3"};
            l.t["mtp_main_norm.weight"] = {5120, 1, 0, "F32"};
        } else if (l.id == 2) {
            l.t["mtp_norm.weight"] = {5120, 1, 0, "F32"};
            l.t["mtp_markov_embed.weight"] = l.t["mtp_markov_head.weight"] = {s.vocab, 256, 0, "F32"};
            l.t["mtp_confidence.weight"] = {1, 5376, 0, "F32"};
        }
        l.t["hc_attn_base.weight"] = l.t["hc_ffn_base.weight"] = {24, 1, 0, "F32"};
        l.t["ffn_gate_inp.weight"] = {n, 5120, 0, "BF16"};
        l.t["exp_probs_b.bias"] = l.t["exp_probs_b_vl.bias"] = {n, 1, 0, "F32"};
        l.expert[0] = l.expert[2] = l.t["ffn_gate_shexp.weight"] =
            l.t["ffn_up_shexp.weight"] = {2304, 5120, 0, "F8_E4M3"};
        l.expert[1] = l.t["ffn_down_shexp.weight"] = {5120, 2304, 0, "F8_E4M3"};
        for (const auto& [role, x] : l.t) {
            const auto hf = vegajet::ds41::hf_name_of(scope, role);
            if (role.find("_shexp.") != std::string::npos || role == "attn_q_b.weight" || role == "attn_o_b.weight" ||
                role == "indexer.attn_q_b.weight")
                add(hf, x.rows, x.cols, 0, w4);
            else if (x.dtype == "F8_E4M3") {
                add(hf, x.rows, x.cols, fp8);
                add(hf.substr(0, hf.size() - 7) + ".scale", x.rows / 32, x.cols / 32, fp8);
            } else if (x.rows == 1 && role != "mtp_confidence.weight")
                add(hf, x.cols, 1, 0);
            else
                add(hf, x.rows, x.cols, x.dtype == "BF16" ? bf16 : 0);
        }
        for (unsigned j = 0; j < n; ++j)
            for (auto role : {"gate", "up", "down"}) {
                const bool down = !std::strcmp(role, "down");
                add(vegajet::ds41::hf_name_of(scope, std::string("ffn_") + role + "_exps.weight", l.mtp ? 2 * j : j),
                    down ? 5120 : 2304, down ? 2304 : 5120, 0, l.mtp || !l.fitq_signed ? w3 : t3);
            }
    }
    for (const auto& entry : totals)
        man.formats.push_back(entry.second);
    // Only the format totals and index are needed for this synthetic pack.
    man.patterns.push_back(
        {"embed.weight", "embed", "BF16", "BF16", 0, s.vocab, s.hidden, 1, 2ull * s.vocab * s.hidden});
    man.data_bytes = r.index.data_bytes;
    std::string why;
    require(man.save(r.pack_dir, &why) && r.index.save(r.pack_dir, &why) && r.index.load(r.pack_dir, &why), why);
    auto path = r.pack_dir + "/sparse.vjdata";
    std::ofstream(path).close();
    fs::resize_file(path, man.data_bytes);
    r.recipe = vmplan::Ds41Recipe::DTrunkW4;
    r.plan = vmplan::lower_ds41(s, r.recipe, 3);
    for (auto& x : r.plan.missing)
        std::cerr << x.capability << '\n';
    CHECK(r.plan.complete());
}

// Exercise the real disk slicer on the last expert at the narrowest and
// widest layers. Distinct markers catch reusing rank 0's N or K slice.
void giga_slices(const bringup::Result& r) {
    std::string why;
    ve::WeightStreamer ws;
    require(ws.open(r.pack_dir, &why), why);
    CHECK(ws.fitq_signed() && ws.fitq_layers().size() == 40);
    std::fstream payload(r.pack_dir + "/sparse.vjdata", std::ios::binary | std::ios::in | std::ios::out);
    for (auto name : {"layers.1.ffn.experts.95.w1.weight", "layers.39.ffn.experts.223.w2.weight"}) {
        const auto* e = r.index.find(name);
        CHECK(e && e->format == mf::VJ_FMT_FITQ_T3);
        const bool down = e->rows == 5120;
        std::vector<uint16_t> scales(e->rows, 0x3c00);
        payload.seekp(e->offset + e->bytes - 2 * e->rows);
        payload.write(reinterpret_cast<const char*>(scales.data()), 2 * scales.size());
        for (unsigned t = 0; t < 3; ++t) {
            payload.seekp(e->offset + Bytes(t) * 48 * 96 * (down ? 1 : 320));
            payload.put(char(t + 1));
        }
        payload.flush();
        CHECK(payload);
        for (unsigned t = 0; t < 3; ++t) {
            ve::TensorImage img;
            float unit = 0;
            const Bytes row = down ? 0 : t * 768, col = down ? t * 768 : 0;
            require(
                ws.fitq_image(name, row, row + (down ? 5120 : 768), col, col + (down ? 768 : 5120), &img, &unit, &why),
                why);
            CHECK(unit == mf::kFitqT3Unit && img.bytes.front() == t + 1 && img.bytes.back() == 0x3c);
            CHECK(img.bytes.size() == mf::fitq_t3_bytes(down ? 5120 : 768, down ? 768 : 5120));
        }
    }
}

struct GigaBackend final : Backend {
    using Backend::Backend;
    std::vector<ve::BatchDispatch> packets[3];
    std::vector<size_t> chunks[3];
    bool pending[3]{};
    bool submit_batch_dispatches(uint32_t t, const std::vector<ve::BatchDispatch>& ds, std::string*) override {
        CHECK(!ds.empty() && ds.size() <= preflight_guards::kAqlChunkCapPackets);
        packets[t].insert(packets[t].end(), ds.begin(), ds.end());
        return true;
    }
    bool wait(uint32_t t, std::string*) override {
        if (pending[t]) {
            for (const auto& c : chunks)
                CHECK(c == chunks[0]);
            pending[t] = false;
        }
        return true;
    }
    bool download(uint32_t, void* dst, uint64_t va, size_t n, std::string*) override {
        CHECK(va);
        std::memset(dst, 0, n);
        return true;
    }
    bool submit_batch_dispatches_verify_chunk(uint32_t t, const std::vector<ve::BatchDispatch>& ds, uint64_t,
                                              std::string* why) override {
        CHECK(!ds.empty() && ds.size() <= preflight_guards::kAqlVerifyChunkCapPackets);
        if (!preflight_batch_dispatches_verify(ds, 1, why)) return false;
        CHECK(!pending[t]);
        pending[t] = true;
        chunks[t].push_back(ds.size());
        packets[t].insert(packets[t].end(), ds.begin(), ds.end());
        return true;
    }
};

template <class A> A giga_arg(const ve::BatchDispatch& d) {
    A a{};
    CHECK(d.kernarg_bytes == sizeof a && d.barrier && d.grid_x && d.wg_x && !(d.grid_x % d.wg_x));
    std::memcpy(&a, d.kernarg, sizeof a);
    return a;
}

void giga_packets(const std::vector<ve::BatchDispatch>& ds, const ve::RankState& st, const Schedule& schedule,
                  unsigned rank, unsigned m, unsigned& epoch, uint32_t pos, bool seed, uint64_t anc = 0) {
    const auto& ko = st.ds41_verify_k;
    const auto& tr = st.ds41_tree;
    unsigned ropes = 0, csa = 0, reduce = 0, selects = 0;
    unsigned layer = 0, keys = 0;
    const auto scalar = std::find_if(st.standalone.begin(), st.standalone.end(),
                                     [](const auto& sd) { return sd.symbol == "vj_ds41_fitq_down_h128"; });
    const bool recipe_e = !schedule.front().tile;
    CHECK((scalar == st.standalone.end()) == recipe_e);
    unsigned downs = 0;
    for (size_t i = 0; i < ds.size(); ++i) {
        const auto& p = ds[i];
        if (p.bar0_collective && !p.bar0_epoch_stream) {
            CHECK(p.system_collective && p.bar0_epoch > epoch && p.bar0_tiles && p.bar0_tiles <= 64);
            epoch = p.bar0_epoch;
        }
        if (anc) {
            if (p.kernel_object == tr.k_rope) {
                const auto a = giga_arg<vjds41tree::RopeRingTreeArgs>(p);
                CHECK(a.anc == anc && a.rope.ring.start_pos == pos && a.tree_win && p.grid_z == m);
                ++ropes;
            }
            csa += p.kernel_object == tr.k_csa;
            reduce += p.kernel_object == tr.k_reduce;
            selects += p.kernel_object == tr.k_select;
            if (p.kernel_object == tr.k_mx4_write) {
                const auto a = giga_arg<vjidx::TreeIdxArgs>(p);
                CHECK(a.anc == anc && a.rows.pos0 == pos && p.grid_y == m && a.rows.stride[1] == 68);
                CHECK(a.tree && a.tree_stride == 80 && tr.find(a.rows.base[1]) && tr.find(a.rows.base[1])->tree == a.tree);
                ++keys;
            }
        }
        if (p.kernel_object == ko.at("vj_ds41_ikey_mx4_write_m12")) {
            CHECK(!anc);
            const auto arg = giga_arg<vjidx::Args>(p);
            CHECK(arg.pos0 == pos && p.grid_y == m && arg.stride[1] == 68 && arg.ratio);
            const auto& regions = st.prefix_kv_regions;
            const auto kv = std::find_if(regions.begin(), regions.end(),
                                         [&](const auto& reg) { return reg.kind == 2 && reg.va == arg.base[1]; });
            CHECK(kv != regions.end() && arg.destination(m - 1) + 68 <= kv->va + kv->bytes);
            if (pos + m == 1048576) CHECK(arg.destination(m - 1) + 68 == kv->va + kv->bytes);
            ++keys;
        }
        if (recipe_e) {
            CHECK(anc && m == 3);
            layer += p.kernel_object == ko.at("vj_verify_pmc_gu3");
            downs += p.kernel_object == ko.at("vj_verify_pmc_down3");
            continue;
        }
        if (p.kernel_object == scalar->kernel_object) {
            CHECK(m == 1 && layer < 40 && i >= 3 && i + 2 < ds.size());
            const auto gu = giga_arg<fitq_hdr::GuArgs>(ds[i - 3]);
            const auto down = giga_arg<fitq_hdr::RoutedArgs>(p);
            const auto combine = giga_arg<vjds41spec::K7DownArgs>(ds[i + 2]);
            CHECK(gu.gate.experts == schedule[layer].n && down.experts == gu.gate.experts);
            CHECK(gu.gate.ids == down.ids && down.ids == combine.idx && down.gemv.out == combine.down_img);
            CHECK(combine.ar.epoch == ds[i + 2].bar0_epoch && ds[i + 2].bar0_tiles == 59);
            ++layer;
        }
        if (p.kernel_object != ko.at("vj_ds41_fitq_groups")) continue;
        const bool pair = ko.count(vmds41::kFitqBatchGu);
        const auto dn = i + (pair ? 4 : 6);
        CHECK(m > 1 && dn + 5 < ds.size() && layer < 40);
        const auto prep = giga_arg<fitq_verify::Prep>(p);
        CHECK(prep.m == m && prep.experts == schedule[layer].n && prep.ids && prep.groups);
        const char* names[] = {"vj_ds41_fitq_groups",      "vj_ds41_fitq_act_bridge",  "vj_ds41_fitq_t3_verify_m",
                               "vj_ds41_fitq_t3_verify_m", "vj_ds41_fitq_inverse_hdr", "vj_ds41_fitq_act_bridge",
                               "vj_ds41_fitq_down_h128_m", "vj_ds41_fitq_w4_pack", "vj_ds41_fitq_w4_gu",
                               "vj_ds41_fitq_w4_act", "vj_ds41_fitq_w4_combine"};
        const unsigned wg[] = {128, 512, 256, 256, 64, 384, 512, 256, 128, 256, 128};
        const unsigned blocks[] = {1, 1, 48, 48, 6, 1, 40, 20, 192, 3, 320};
        const unsigned bytes[] = {24, 32, 72, 72, 48, 32, 72, 64, 64, 64, 256};
        const auto fused = giga_arg<fitq_hdr::RoutedArgs>(ds[dn]);
        if (pair) {
            const auto a = giga_arg<fitq_hdr::GuArgs>(ds[i + 2]);
            const auto b = giga_arg<fitq_verify::GuBridge>(ds[i + 3]);
            CHECK(ds[i + 2].kernel_object == ko.at(vmds41::kFitqBatchGu) && ds[i + 2].wg_x == 512 &&
                  ds[i + 2].grid_x == 48 * 512 && ds[i + 2].grid_y == 6 * m);
            CHECK(ds[i + 3].kernel_object == ko.at(vmds41::kFitqBatchBridge) && ds[i + 3].wg_x == 384 &&
                  ds[i + 3].grid_x == 384 && ds[i + 3].grid_y == 6 * m);
            CHECK(a.gate.ids == prep.groups && a.gate.experts == prep.experts && fitq_hdr::valid(a.gate.gemv));
            CHECK(a.gate.gemv.out == b.gate && a.up_out == b.up && b.frames == fused.gemv.act_buf);
            CHECK(b.signs_in + 96 == fused.gemv.signs_out && b.signs_out + 96 == b.signs_in);
            for (const auto& role : {std::string("gate"), std::string("up")}) {
                const auto bank = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
                const auto w = std::find_if(st.weights.begin(), st.weights.end(), [&](const auto& x) { return x.name == bank; });
                CHECK(w != st.weights.end() && (role == "gate" ? a.gate.gemv.codes : a.up_codes) == w->va &&
                      a.gate.stride == w->expert_w_stride && w->experts == prep.experts);
            }
        }
        for (unsigned j = 0; j < std::size(names); ++j) {
            if (pair && j >= 2 && j < 6) continue;
            const auto& d = ds[j < 6 ? i + j : dn + j - 6];
            CHECK(d.kernel_object == ko.at(names[j]) && d.barrier && d.kernarg_bytes == bytes[j]);
            CHECK(d.wg_x == wg[j] && d.grid_x == blocks[j] * wg[j] &&
                  d.grid_y == (j == 0 || j == 10 ? 1 : j == 8 ? 2 : j == 1 || j >= 7 ? m : 6 * m));
            if (j == 2 || j == 3 || j == 6) {
                auto r = giga_arg<fitq_hdr::RoutedArgs>(d);
                CHECK(r.ids == prep.groups && r.experts == prep.experts && fitq_hdr::valid(r.gemv));
                const auto role = j == 2 ? "gate" : j == 3 ? "up" : "down";
                const auto bank = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
                const auto w =
                    std::find_if(st.weights.begin(), st.weights.end(), [&](const auto& a) { return a.name == bank; });
                CHECK(w != st.weights.end() && r.gemv.codes == w->va && r.stride == w->expert_w_stride);
                CHECK(r.stride == mf::fitq_t3_bytes(r.gemv.rows, r.gemv.k) && w->experts == r.experts);
                CHECK(w->bytes == align256(Bytes(r.stride) * r.experts + (j == 6 ? 1472 : 0)));
            }
        }
        const auto gu = giga_arg<fitq_verify::W4Gu>(ds[dn + 2]);
        const auto down = giga_arg<vjds41spec::K7DownArgs>(ds[dn + 4]);
        CHECK(gu.m == m && down.pad == m && down.experts == prep.experts && down.idx == prep.ids);
        CHECK(gu.work == down.down_img + m*6*5120*4 && gu.gate && gu.up && gu.x && gu.limit == 10.f);
        CHECK(gu.eaq == down.eaq && gu.eas == down.eas && gu.easum == down.easum);
        CHECK(!std::memcmp(ds[dn + 1].kernarg, &gu, sizeof gu) && !std::memcmp(ds[dn + 3].kernarg, &gu, sizeof gu));
        CHECK(prep.groups == down.down_img + 12 * vmds41::kFitqScratch && down.down_img == fused.gemv.out);
        CHECK(fused.gemv.signs_out == fused.gemv.codes + uint64_t(fused.experts) * fused.stride + 832);
        const auto& post = ds[dn + 5];
        const auto ar = giga_arg<vjds41split::ArArgs>(post);
        CHECK(ar.partial == down.ar.out && ar.partial == st.ds41_verify_v3_scratch && ar.out == post.bar0_va);
        CHECK(ar.write_out && ar.me == rank && ar.M == m && ar.epoch == post.bar0_epoch &&
              ar.rx == st.ds41_verify_boundary_rx);
        CHECK(post.bar0_collective && post.bar0_tiles == 40 && post.grid_x == 40 * 256 && post.wg_x == 256);
        ++layer;
    }
    CHECK(layer == 40 && (seed || keys == 4));
    if (recipe_e) CHECK(downs == 40);
    if (anc) {
        CHECK(ropes == 40 && csa == 40 && reduce == 40);
        if (pos > 1024) CHECK(selects);
    }
}

// Compare scalar rebasing with the device's shape decoder and row arithmetic.
// Padding would win every selection if it were admitted as real experts.
void giga_router_stride() {
    constexpr unsigned pitch = 384, rows = 128;
    for (unsigned e : {64u, 128u, 160u, 192u, 384u}) {
        const auto shape = vj_router_shape(e, pitch);
        CHECK(vj_router_shape(e, 0) == e && vj_router_shape(e, e) == e);
        CHECK(vj_router_experts(shape) == e);
        std::vector<float> logits(rows * pitch, 1000.f), bias(pitch);
        for (unsigned i = 0; i < e; ++i) bias[i] = (i % 5) * 0.015625f;
        bool caught_compact = false;
        for (unsigned t = 0; t < rows; ++t) {
            float* row = logits.data() + t * pitch;
            for (unsigned i = 0; i < e; ++i)
                row[i] = t ? (int((i * 13 + t * 7) % 97) - 48) * 0.125f : 0.f;
            const auto select = [&](const float* p, int n, int* ids, float* weights) {
                return vj_router_wave_host<6, 6>(p, bias.data(), n, 6, 1.25f, 1.5f,
                                                 t % 2 ? 0.65f : 0.f, 2, 1, ids, weights);
            };
            int ref[6], got[6];
            float rw[6], gw[6];
            const int k = select(row, e, ref, rw);
            CHECK(select(logits.data() + vj_router_row_offset(shape, t), vj_router_experts(shape), got, gw) == k);
            CHECK(!std::memcmp(ref, got, sizeof ref) && !std::memcmp(rw, gw, sizeof rw));
            if (!t) CHECK(got[0] == 4 && got[1] == 9);
            if (e < pitch && t == 1) {
                select(logits.data() + t * e, e, got, gw);
                caught_compact = std::memcmp(ref, got, sizeof ref) || std::memcmp(rw, gw, sizeof rw);
            }
        }
        CHECK(e == pitch || caught_compact);
    }
}

int giga_test(bool fuse_gu = false, bool rescue = false, bool recipe_e = false, bool wide = false) {
    Fixture tmp;
    const auto schedule = recipe_e ? recipe_e_schedule() : giga_schedule();
    const char* label = recipe_e ? "Recipe E" : "GIGA";
    bringup::Result r;
    r.pack_dir = tmp.dir;
    const auto path = r.pack_dir + "/shortlist.txt";
    std::ofstream sl(path);
    sl << "# vegajet fr-spec frequency table v1\n# vocab 129280\n";
    for (unsigned i = 0; i < 32768; ++i)
        sl << i << ' ' << 32768 - i << '\n';
    sl.close();
    CHECK(sl);
    std::vector<std::string> keys;
    for (auto e = environ; *e; ++e) {
        const std::string entry(*e);
        if (!entry.rfind("VJ_", 0) || !entry.rfind("VEGAJET_", 0)) keys.push_back(entry.substr(0, entry.find('=')));
    }
    for (auto& key : keys)
        ::unsetenv(key.c_str());
    ::setenv("VEGAJET_DSPARK_SHORTLIST", path.c_str(), 1);
    ::setenv("VEGAJET_DS41_VERIFY", "12", 1);
    if (fuse_gu) ::setenv("VJ_DS41_FITQ_VERIFY_GU_FUSE", "1", 1);
    if (rescue) ::setenv("VJ_DS41_PROSE_ROOT_RESCUE", "1", 1);
    if (!recipe_e)
        for (auto key : {"VJ_DS41_FITQ_T3", "VJ_DS41_FITQ_VERIFY_BATCH", "VJ_DS41_FITQ_GU_FUSE", "VJ_DS41_FITQ_DOWN_H128"})
            ::setenv(key, "1", 1);
    for (auto key : {"VJ_DS41_DSPARK", "VJ_DS41_IKEY_MXFP4",
                     "VJ_DS41_COMPACT_VERIFY_ARENA", "VJ_DS41_TIGHT_ROUTER"})
        ::setenv(key, "1", 1);
    ::setenv("VEGAJET_PREFIX_CACHE_SPILL", "0", 1);
    if (wide) for (auto key : {"VJ_DS41_FAST_PREFILL", "VJ_DS41_FITQ_FAST_PREFILL", "VJ_DS41_FITQ_FAST_PREFILL_V2"})
        ::setenv(key, "1", 1);
    apply_ds41_promoted_defaults();
    if (!recipe_e && !wide) CHECK(hot::ds41_verify_env_on("VJ_DS41_PROMPT_SEED_BATCH"));
    CHECK(hot::ds41_verify_env_on("VJ_DS41_FAST_PREFILL") == wide);
    giga_fixture(r, schedule);
    if (!recipe_e) giga_slices(r);
    std::string why;
    auto ex = bringup::build_executor(r, {}, &why);
    require(bool(ex), why);
    constexpr Bytes recipe_cap = (302 * (1ull << 30) / 10 - outside) / (2 * MiB) * (2 * MiB);
    const Bytes cap = wide ? 32427003904ull : recipe_e ? recipe_cap : arena;
    auto be = std::make_shared<GigaBackend>(cap);
    ve::Options vo;
    vo.tp = 3;
    vo.dp = 1;
    vo.ctx = 1048576;
    vo.max_batch_slots = 1;
    vo.upload_weights = false;
    vo.plan_override = std::make_shared<const vmplan::TokenPlan>(r.plan);
    vo.tokenize = [](const serve::GenerateRequest&) { return std::vector<int32_t>{1}; };
    vo.detokenize = [](int32_t) { return std::string(); };
    auto engine = ve::VmEngine::create(*ex, be, vo, &why);
    require(bool(engine), why);
    auto& states = engine->replicas().at(0)->st;
    CHECK(states.size() == 3);
    for (unsigned t = 0; t < 3; ++t) {
        const auto& st = states[t];
        CHECK(st.ds41_verify && st.hybrid_verify_rows == 12 && !st.dspark_ids.empty());
        if (wide) {
            CHECK(st.ds41_prefill && st.ds41_prefill_max_M >= 128 && st.verify_pitch == 12);
            CHECK(st.wide_score_bytes == 4 * MiB && st.wide_row_bytes * 10 < 18 * MiB);
            CHECK(st.ds41_verify_layout.bytes_per_token > 5500000);
            CHECK(be->arena(t).used() <= cap);
            std::cout << "wide rank=" << t << " verify=" << st.ds41_verify_layout.bytes_per_token
                      << " row=" << st.wide_row_bytes << " grant=" << st.ds41_prefill_max_M
                      << " final_used=" << be->arena(t).used() << '\n';
            continue;
        }
        CHECK(st.batch_M == 12);
        CHECK(bool(st.ds41_verify_k.count(vmds41::kFitqBatchGu)) == fuse_gu);
        const auto rank = inspect(engine->plan(), states, t, be->arena(t), schedule, 12);
        CHECK(rank.signs == (recipe_e ? 0 : 40 * align256(1472)) && !st.dspark_replay.launches.empty());
        CHECK(rank.used + reserve <= cap);
        std::cout << label << " rank=" << t << " synthetic used_plus_outside=" << rank.used + outside << '\n';
        if (recipe_e) continue;
        unsigned n = 0;
        for (const auto& sd : st.standalone)
            if (sd.symbol == "vj_ds41_fitq_down_h128") {
                const auto& tl = st.launches.at(sd.launch);
                CHECK(sd.layer == int(n) && tl.direct_kernarg && tl.direct_bytes == 72 && tl.grid_y == 6 &&
                      tl.grid_x == 512 * 40);
                fitq_hdr::RoutedArgs a{};
                std::memcpy(&a, tl.direct_kernarg, sizeof a);
                CHECK(a.experts == schedule[n].n &&
                      a.gemv.signs_out == a.gemv.codes + Bytes(a.experts) * a.stride + 832);
                CHECK(sd.launch >= 4 && sd.launch + 2 < st.launches.size());
                CHECK(st.launches.at(sd.launch - 3).direct_bytes == sizeof(fitq_hdr::GuArgs));
                packets({st.launches.begin() + sd.launch - 4, st.launches.begin() + sd.launch + 3});
                ++n;
            }
        CHECK(n == 40);
    }
    if (wide) {
        const auto cone = [&](unsigned pos, unsigned m, unsigned depth) {
            for (auto& ds : be->packets) ds.clear();
            require(ve::Ds41VerifyPacketsTest::cone(*engine, &why, pos, m, depth), why);
            for (const auto& ds : be->packets) {
                CHECK(ds.size() == be->packets[0].size());
                CHECK(std::count_if(ds.begin(), ds.end(), [](const auto& d) { return d.bar0_collective; }) == 2 * depth);
            }
        };
        cone(0, 32, 38);
        cone(32, 9, 38);
        cone(41, 128, 39);
        giga_router_stride();
        for (const auto& ds : be->packets) {
            unsigned routers = 0, padded = 0;
            for (const auto& d : ds) {
                if (d.kernarg_bytes != 76) continue;
                uint32_t m, shape;
                std::memcpy(&m, d.kernarg + 40, 4);
                std::memcpy(&shape, d.kernarg + 44, 4);
                CHECK(routers < 39 && m == 128 && d.barrier);
                const unsigned e = schedule[routers++].n;
                CHECK(vj_router_experts(shape) == e);
                CHECK(vj_router_row_offset(shape, 1) == (e <= 192 ? 384u : e));
                CHECK(d.grid_x == d.wg_x * (e > 128 && e <= 192 ? m : m / 4));
                padded += shape != e;
            }
            CHECK(routers == 39 && padded == 26);
            const unsigned saved = padded * (128 - 1);
            // Sparse CPU fixture has six fewer non-router packets than the trace.
            CHECK(saved == 3302 && ds.size() == 5836 - saved);
            CHECK(5842 - saved == 2540);
        }
        std::cout << "GIGA M=128 depth=39 packets/rank=" << be->packets[0].size() << '\n';
        require(ve::Ds41VerifyPacketsTest::run(*engine, &why, 169, 12, true), why);
        if (std::all_of(states.begin(), states.end(), [](const auto& st) { return st.ds41_prefill_max_M >= 256; }))
            cone(181, 256, 21);
        return 0;
    }
    unsigned epochs[3]{};
    const auto run = [&](uint32_t pos, unsigned m, bool seed, bool replay = false, const ds41tree::Tree* tree = nullptr) {
        bool hit = false;
        for (auto& ds : be->packets)
            ds.clear();
        for (auto& c : be->chunks)
            c.clear();
        require(ve::Ds41VerifyPacketsTest::run(*engine, &why, pos, m, seed, &hit, tree), why);
        CHECK(!replay || hit);
        for (unsigned t = 0; t < 3; ++t) {
            CHECK(!be->pending[t] && be->packets[t].size() == be->packets[0].size());
            giga_packets(be->packets[t], states[t], schedule, t, m, epochs[t], pos, seed, tree ? tree->anc : 0);
            CHECK(epochs[t] == epochs[0]);
        }
        std::cout << label << " pos=" << pos << " M=" << m << " seed=" << seed << " replay=" << hit
                  << " packets/rank=" << be->packets[0].size() << " chunks=" << be->chunks[0].size()
                  << " last epoch=" << epochs[0] << '\n';
    };
    if (rescue) {
        const auto tree = ds41tree::make_root_rescue(1, {2}, 3, .5f, 2);
        CHECK(tree.M == 3 && tree.anc == 0x050301);
        const int32_t pred[] = {3, 4, 5};
        const auto win = ds41tree::accept(tree, pred);
        CHECK(win.accepted == 1 && win.rows[1] == 2 && win.bonus == 5);
        for (const auto& st : states) {
            CHECK(st.dspark_prose_tree && st.dspark_tree_twins == 2 && st.dspark_tree_b_va && st.ds41_tree.ready);
            CHECK(st.ds41_tree.k_select && st.ds41_tree.k_mx4_score && st.ds41_tree.k_mx4_write);
            ve::BatchDispatch commit{};
            CHECK(hot::ds41_tree_commit_dispatch(st, 127, win, commit));
            CHECK(commit.kernel_object == st.ds41_tree.k_commit && commit.grid_x == st.ds41_tree.commits.size() * 256);
            CHECK(giga_arg<vjds41tree::CommitArgs>(commit).path == 2);
        }
        for (unsigned pos : {31u, 127u, 512u, 4096u, 1048573u}) run(pos, 3, false, false, &tree);
        std::cout << label << " TP3 M3 rescue: tree attention, packed index, grouped MoE and runner commit PASS\n";
        return 0;
    }
    run(0, 12, true);
    run(128, 2, true);
    run(512, 1, true);
    for (unsigned m = 1; m <= 12; ++m)
        run(1024 + 16 * m, m, false);
    run(1048528, 12, true);
    run(1048540, 12, true);
    CHECK(be->chunks[0].size() > 1);
    run(1048552, 12, false);
    run(1048564, 12, false, true);

    // Negative controls: no packet may reach a rank past its absolute key
    // allocation, even on a warm prompt template. A scalar stride mismatch
    // must not be used to recover the grouped down bank.
    for (auto& ds : be->packets)
        ds.clear();
    CHECK(!ve::Ds41VerifyPacketsTest::run(*engine, &why, 1048565, 12, true));
    CHECK(why.find("context") != std::string::npos);
    for (const auto& ds : be->packets)
        CHECK(ds.empty());
    auto& st = states.front();
    size_t i = 0;
    while (i < st.standalone.size() && st.standalone[i].symbol != "vj_ds41_fitq_down_h128")
        ++i;
    auto& stride = st.standalone_args->at(i).at(offsetof(fitq_hdr::RoutedArgs, stride));
    stride ^= 1;
    std::vector<vmling::VerifyStep> steps;
    CHECK(!hot::ds41_k7_batch_steps(engine->plan(), states, st, i + 1, i + 2, 12, true, &steps, &why, true));
    CHECK(why.find("inconsistent down bank") != std::string::npos && steps.empty());
    stride ^= 1;

    // Same total size, bad mapping: a repeated source ID used to leave a
    // full router silently unsliced, or go unnoticed on a pre-sliced one.
    r.manifest.prune.layers.at(1).ids.at(1) = 0;
    require(r.manifest.save(r.pack_dir, &why), why);
    ve::WeightStreamer ws;
    CHECK(!ws.open(r.pack_dir, &why) && why.find("invalid keep id") != std::string::npos);
    std::cout << "GIGA 6248E signed T3 TP3 1M: scalar, grouped, replay and negative controls PASS\n";
    return 0;
}
