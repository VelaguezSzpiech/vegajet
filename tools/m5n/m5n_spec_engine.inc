// SPDX-License-Identifier: AGPL-3.0-only
// Included inside `struct Engine` (vj_m5n_engine.cpp): draft-head shortlist and the depth-3 MTP block (blk.40).

    void load_mtp(Rank& s) {
        const std::string p = "blk." + std::to_string(vm::kMtpBlock) + ".nextn.";
        load_block(s, s.mtp, vm::kMtpBlock);
        s.eh_proj = mat(s, L.q8(p + "eh_proj.weight"));
        s.shared_norm = up(s, L.f32(p + "shared_head_norm.weight"));
        s.enorm = up(s, L.f32(p + "enorm.weight"));
        s.hnorm = up(s, L.f32(p + "hnorm.weight"));
        if (cap >= kPrefillMinM) {
            s.mtp_last_h = f(s, D);
            s.mtp_inq = static_cast<int8_t*>(s.q.alloc(size_t(cap) * 2 * D));
            s.mtp_ins = f(s, size_t(cap) * (2 * D / 32));
        }
        s.mtp_in = f(s, size_t(cap) * 2 * D);
        s.mtp_x = f(s, size_t(cap) * D);
        // Draft shortlist: the first `shortlist` vocabulary rows (tekken ids follow merge rank, so these are the
        // frequent tokens), split over the ranks on 32-row boundaries. It changes acceptance, never the output.
        const uint32_t per = (shortlist / R + 31) / 32 * 32, begin = L.rank * per,
                       end = L.rank + 1 == R ? shortlist : begin + per;
        const GgufTensorInfo& t = L.info("output.weight");
        if (t.type != 8 || begin >= end || end > t.ne[1]) die("output.weight: unexpected type or bad shortlist");
        const uint8_t* src = L.data("output.weight");
        Loader::Q8 m;
        m.rows = end - begin;
        m.cols = D;
        m.q.resize(size_t(m.rows) * D);
        m.d.resize(size_t(m.rows) * D / 32);
        for (size_t b = 0; b < size_t(m.rows) * D / 32; ++b) {
            const size_t row = begin + b / (D / 32);
            const size_t token = draft_map.empty() ? row : draft_map.at(row);
            const uint8_t* blk = src + (token * (D / 32) + b % (D / 32)) * 34;
            std::memcpy(&m.d[b], blk, 2);
            std::memcpy(&m.q[b * 32], blk + 2, 32);
        }
        L.done("output.weight", src);
        s.out_short = mat(s, m);
        s.short_base = begin;
    }

    // Input rows x = eh_proj[rms(embed) * enorm, rms(h before) * hnorm], placed into all three streams. h0 / h: the
    // hidden state before row 0 and the rows that precede the others, on this card.
    void mtp_front(Rank& s, const int* toks, const float* h0, const float* h) {
        vm::MtpFrontKA a{s.embd.q, s.embd.d, h0, h, s.enorm, s.hnorm, s.mtp_in, {}};
        if (M > vm::kMtpFrontRows) die("draft block: too many rows");
        for (uint32_t t = 0; t < M; ++t) {
            if (toks[t] < 0 || uint32_t(toks[t]) >= vm::kVocab) die("token id out of range");
            a.tok[t] = uint32_t(toks[t]);
        }
        s.q.dispatch(s.k.mtp_front, a, true, M, 1, 1, 1024);
        gemv(s, true, s.mtp_in, {{s.eh_proj, s.mtp_x, D}});
        const Write spread{{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        write_mix(s, true, &spread, s.mtp_x, nullptr, {});
    }

    // Records the full MTP block over `rows` rows at positions base..; its normed hidden is left in Rank::h.
    // The caller submits.
#ifdef M5N_PACKED
    // Make the last window contiguous only when a one-lane draft straddles the wrap.
    void run_draft(uint32_t base) {
        if (lane_step) return run_block(-1, "");
        const auto save = pos;
        const unsigned cursor = base % ring;
        const unsigned keep = std::min(base, std::min(dwindow - 1, ring - M));
        const unsigned extra = cursor < keep ? ring : 0, shift = extra + cursor - keep;
        for (auto& s : r) {
            if (extra) draft_copy(s, s.mtp.kv + live_bytes, s.mtp.kv, cursor * mk::kKvRow);
            s.mtp.kv += shift * mk::kKvRow;
            s.mtp.ikey += shift * mk::kIkeyRow;
        }
        pos = keep;
        run_block(-1, "");
        pos = save;
        for (auto& s : r) {
            s.mtp.kv -= shift * mk::kKvRow;
            s.mtp.ikey -= shift * mk::kIkeyRow;
            if (extra)
                draft_copy(s, s.mtp.kv + cursor * mk::kKvRow, s.mtp.kv + live_bytes + cursor * mk::kKvRow,
                           M * mk::kKvRow);
            else if (cursor + M > ring)
                draft_copy(s, s.mtp.kv, s.mtp.kv + live_bytes, (cursor + M - ring) * mk::kKvRow);
        }
    }
#endif
    void mtp_run(const int* toks, uint32_t rows, uint32_t base, const std::function<std::array<const float*, 2>(Rank&)>& before) {
        if (base + rows > ctx_rows) die("MTP context capacity exceeded");
        M = rows;
        const uint32_t at = pos;
        pos = base;
        for (auto& s : r) {
            const auto [h0, h] = before(s);
            mtp_front(s, toks, h0, h);
            write_mix(s, true, nullptr, nullptr, nullptr,
                      {read_of(s.mtp.attn_read, s.mtp.attn_norm, s.h), read_of(s.mtp.moe_read, s.mtp.pre_exp_norm, s.sc)});
        }
#ifdef M5N_PACKED
        run_draft(pos);
#else
        run_block(-1, "");
#endif
        const Gates first{{1.0f, 0.0f, 0.0f}};
        for (auto& s : r) write_mix(s, true, nullptr, nullptr, nullptr, {read_of(first, s.shared_norm, s.h)});
        pos = at;
    }

    // mtp_append for a whole prefill chunk (rows 0..rows-1 of the forward being recorded): same rows of the draft block's
    // KV and indexer-key caches, from the fused Q8 kernels. Recorded only.
    void record_mtp_append_gpu(const int* toks, uint32_t rows, uint32_t base) {
        if (!rows) return;
        if (base + rows > ctx_rows) die("MTP context capacity exceeded");
        vm::MtpPrepQ8KA mp{};
        mp.M = rows;
        for (uint32_t t = 0; t < rows; ++t) {
            if (toks[t] < 0 || uint32_t(toks[t]) >= vm::kVocab) die("token id out of range");
            mp.toks[t] = uint32_t(toks[t]);
        }
        struct PrepKvikKA {
            const float* kvik; const float* kn_w; const float* kn_b;
            uint8_t* kv; uint8_t* ikey; uint32_t pos;
        };
        const uint32_t keep_m = M;
        M = rows;
        for (auto& s : r) {
            mp.embd_q = s.embd.q; mp.embd_d = s.embd.d;
            mp.h_cur = s.hb[cur]; mp.prev_h = s.prev;
            mp.enorm = s.enorm; mp.hnorm = s.hnorm;
            mp.out_q = s.mtp_inq; mp.out_s = s.mtp_ins;
            s.q.dispatch(s.k.mtp_prep_q8, mp, true, rows, 1u, 1u, 1024u);
            gemm_q8(s, true, s.eh_proj, s.mtp_inq, s.mtp_ins, s.mtp_x, nullptr, 2u * D, D, 0u, false);
            s.q.dispatch(s.k.mtp_norm_q8,
                         vm::MtpNormQ8KA{s.mtp_x, s.mtp.attn_norm, s.hb[cur], s.mtp_last_h, s.ph2q, s.ph2s, rows, 0u},
                         true, rows, 1u, 1u, 1024u);
            gemm_q8(s, true, s.mtp.kvik, s.ph2q, s.ph2s, s.qkvik_out, nullptr, D, 640u, 0u, true);
            s.q.dispatch(s.k.sattn_prep_kvik,
#ifdef M5N_PACKED
                         PrepKvikKA{s.qkvik_out, s.mtp.kn_w, s.mtp.kn_b, s.mtp.kv, s.mtp.ikey, base % ring},
#else
                         PrepKvikKA{s.qkvik_out, s.mtp.kn_w, s.mtp.kn_b, s.mtp.kv, s.mtp.ikey, base},
#endif
                         true, 5u, rows, 1u, 64u);
#ifdef M5N_PACKED
            if (base % ring + rows > ring)
                draft_copy(s, s.mtp.kv, s.mtp.kv + live_bytes, (base % ring + rows - ring) * mk::kKvRow);
#endif
        }
        M = keep_m;
    }

    // Attention state of committed positions only: nothing else of the MTP block carries over positions.
    // Rows first..first+rows-1 of the last forward, whose positions start at `base`. Recorded only: nothing reads the
    // result before the next draft, which is submitted behind it.
    void mtp_append(const int* toks, uint32_t first, uint32_t rows, uint32_t base) {
        if (!rows) return;
        if (base + rows > ctx_rows) die("MTP context capacity exceeded");
        M = rows;
        const uint32_t at = pos;
#ifdef M5N_PACKED
        pos = base % ring;
#else
        pos = base;
#endif
        for (auto& s : r) {
            const float* h = s.hb[cur];
            mtp_front(s, toks, first ? h + size_t(first - 1) * D : s.prev, h + size_t(first) * D);
            write_mix(s, true, nullptr, nullptr, nullptr, {read_of(s.mtp.attn_read, s.mtp.attn_norm, s.h)});
            Levels lv;
            attention_state(s, s.mtp, lv);
            emit(s, lv);
#ifdef M5N_PACKED
            if (pos + rows > ring) draft_copy(s, s.mtp.kv, s.mtp.kv + live_bytes, (pos + rows - ring) * mk::kKvRow);
#endif
        }
        pos = at;
    }
    // The hidden row that precedes the next token: row `keep - 1` of the last forward.
    void keep_rows(uint32_t keep) {
        for (auto& s : r) s.prev = s.hb[cur] + size_t(keep - 1) * D;
    }

    // ---- drafts for several chats (--lanes with --spec mtp) ----
    using HiddenRow = std::array<const float*, R>;            // one hidden row, on every card
    std::array<HiddenRow, vm::kLaneMaxLanes> lane_prev{};     // the hidden row before a chat's next token
    HiddenRow hidden(uint32_t row) const { HiddenRow h; for (uint32_t k = 0; k < R; ++k) h[k] = r[k].hb[cur] + size_t(row) * D; return h; }
    HiddenRow draft_hidden(uint32_t row) const { HiddenRow h; for (uint32_t k = 0; k < R; ++k) h[k] = r[k].h + size_t(row) * D; return h; }
    // Moves the hidden row of a chat out of the buffers that the next forwards write. Nothing may be recorded or running.
    void keep_lane_h(uint32_t l) {
        for (uint32_t k = 0; k < R; ++k) {
            const float* to = r[k].lane_h + size_t(l) * D;
            if (!lane_prev[l][k] || lane_prev[l][k] == to) continue;
            sys.copy(r[k].lane_h + size_t(l) * D, lane_prev[l][k], D * sizeof(float));
            lane_prev[l][k] = to;
        }
    }
    int prefill_lane(uint32_t l, const std::vector<int>& ids, uint32_t chunk, uint32_t* offset=nullptr) {
        drop_recorded();
        stay_cool();
        if (use_mtp) {
            flush();
            for (uint32_t i = 0; i < lanes; ++i) keep_lane_h(i);
        }
        set_lane(l);
        const int first = prefill(ids, chunk, nullptr, offset);
        if(offset && !use_mtp)flush();
        if (use_mtp) {
            flush();
            for (uint32_t k = 0; k < R; ++k) lane_prev[l][k] = r[k].prev;
            keep_lane_h(l);
        }
        return first;
    }
    // The draft block's input for M unrelated rows: token toks[t] behind the hidden row before[t].
    void lane_front(const std::vector<int>& toks, const std::vector<HiddenRow>& before) {
        for (int t : toks) if (t < 0 || uint32_t(t) >= vm::kVocab) die("token id out of range");
        for (uint32_t k = 0; k < R; ++k) {
            Rank& s = r[k];
#ifdef M5N_PACKED
            if (M <= 20) {
                MultiIn a{s.embd.q, s.embd.d, s.enorm, s.hnorm, s.mtp_in, {}, {}};
                for (unsigned t = 0; t < M; ++t)
                    a.tok[t] = toks[t], a.hist[t] = before[t][k];
                s.q.dispatch(s.front, a, true, M, 1, 1, 1024);
            } else
#endif
                for (uint32_t t = 0; t < M; ++t) {
                    vm::MtpFrontKA a{
                        s.embd.q, s.embd.d, before[t][k], nullptr, s.enorm, s.hnorm, s.mtp_in + size_t(t) * 2 * D, {}};
                    a.tok[0] = uint32_t(toks[t]);
                    s.q.dispatch(s.k.mtp_front, a, !t, 1, 1, 1, 1024);
                }
#ifdef M5N_PACKED
            if (M >= 8 && M <= vm::kLaneMaxRows && s.mtp_inq) {
                s.q.dispatch(s.k.quant, mk::QuantArgs{s.mtp_in, s.mtp_inq, s.mtp_ins, 2 * D, 0, 0}, true, 2 * D / 64, M, 1, 64);
                FastSet t(M, 2);
                t.add(s.eh_proj, s.mtp_inq, s.mtp_ins, s.mtp_x, D).wg_end = D / 8;
                s.q.dispatch(s.direct[M], t.a, true, D / 8, 1, 1, 512);
            } else
#endif
            gemv(s, true, s.mtp_in, {{s.eh_proj, s.mtp_x, D}});
            const Write spread{{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
            write_mix(s, true, &spread, s.mtp_x, nullptr, {});
        }
    }
    struct Draft { int token; float margin; };
    // One draft for each row (all of different chats): the draft block over all of them in one pass, then the 1-bit screen per
    // row. Its hidden rows stay in Rank::h (draft_hidden) for a further draft.
    std::vector<Draft> draft_lanes(const std::vector<vm::LaneRow>& rows, const std::vector<int>& toks, const std::vector<HiddenRow>& before) {
        const uint32_t n = uint32_t(rows.size()), at = pos;
        if (!n || n > kDraftLanes || toks.size() != n || before.size() != n) die("draft: rows out of range");
        for (const vm::LaneRow& w : rows) if (w.lane >= lanes || w.pos >= ctx_rows) die("MTP context capacity exceeded");
        M = n;
        lane_front(toks, before);
        set_lane(n == 1 ? rows[0].lane : 0);
        if (n == 1) pos = rows[0].pos;
        else lane_rows = lane_table(rows, ctx_rows), trunk = lane_step = true;
        if (n > 1 && !fast_m()) die("lanes: drafts need merge, merge_m, cells, half, overlap and bf16 routers");
        for (auto& s : r) {
            const auto reads = {read_of(s.mtp.attn_read, s.mtp.attn_norm, s.h), read_of(s.mtp.moe_read, s.mtp.pre_exp_norm, s.sc)};
            if (n > 1) s.q.dispatch(s.k.write_mix_fast, mix_args(s, nullptr, nullptr, nullptr, reads), true, M, 1, 1, 1024);
            else write_mix(s, true, nullptr, nullptr, nullptr, reads);
        }
#ifdef M5N_PACKED
        run_draft(pos);
#else
        run_block(-1, "");
#endif
        trunk = lane_step = false;
        pos = at;
        uint32_t base = 0;
        for (auto& s : r) {
#ifndef M5N_PACKED
            write_mix(s, true, nullptr, nullptr, nullptr, {read_of(Gates{{1.0f, 0.0f, 0.0f}}, s.shared_norm, s.h)});
#endif
            const auto cand = [&](uint32_t t) { return s.cand + size_t(t) * vm::kDraftCands; };
            const auto logit = [&](uint32_t t) { return s.cand_lg + size_t(t) * vm::kDraftCands; };
#ifdef M5N_PACKED
            const auto& w = screen_head(s);
            if (n >= 8 && w.rows <= 24576 && w.rows % 8 == 0) {
                auto norm =
                    mix_args(s, nullptr, nullptr, nullptr, {read_of(Gates{{1.0f, 0.0f, 0.0f}}, s.shared_norm, s.h)});
                norm.read[0].q = s.hq;
                s.q.dispatch(s.k.write_mix_fast, norm, true, n, 1, 1, 1024);
                FastSet t(n, 2);
                t.add(w, s.hq, nullptr, s.logits, w.rows).wg_end = w.rows / 8;
                s.q.dispatch(s.direct[n], t.a, true, w.rows / 8, 1, 1, 512);
                s.q.dispatch(s.pair, MultiPick{s.logits, s.cand, s.cand_lg, w.rows}, true, 96, n, 1, 64);
            } else {
                write_mix(s, true, nullptr, nullptr, nullptr, {read_of(Gates{{1.0f, 0.0f, 0.0f}}, s.shared_norm, s.h)});
#endif
                for (uint32_t t = 0; t < n; ++t)
                    s.q.dispatch(
                        s.k.draft_screen,
                        vm::DraftScreenKA{s.wbits, s.wscale, s.h + size_t(t) * D, cand(t), screen_head(s).rows}, !t,
                        vm::kDraftScreenWgs);
                for (uint32_t t = 0; t < n; ++t)
                    s.q.dispatch(
                        s.k.draft_rerank,
                        vm::DraftRerankKA{screen_head(s).q, screen_head(s).d, s.h + size_t(t) * D, cand(t), logit(t)},
                        !t, vm::kDraftCands / 4);
#ifdef M5N_PACKED
            }
#endif
            for (uint32_t t = 0; t < n; ++t)
                s.q.dispatch(s.k.draft_top2, vm::DraftTop2KA{cand(t), logit(t), s.result + 4 * t, base}, !t, 1, 1, 1, 64);
            base += screen_head(s).rows;
        }
        flush();
        std::vector<Draft> out;
        for (uint32_t t = 0; t < n; ++t) {
            out.push_back({0, 0});
            const auto row = read_screened(4 * t, &out[t].margin);
            if (!draft_map.empty() && size_t(row) >= draft_map.size()) die("invalid draft index");
            out[t].token = draft_map.empty() ? row : int(draft_map[row]);
        }
        return out;
    }
    // Attention state of the draft block for committed rows of any chats (what mtp_append does for one chat). Recorded only.
    void append_lanes(const std::vector<vm::LaneRow>& rows, const std::vector<int>& toks, const std::vector<HiddenRow>& before) {
        set_lane(0);
        for (size_t i = 0; i < rows.size(); i += kDraftLanes) {
            const size_t e = std::min(rows.size(), i + kDraftLanes);
            M = uint32_t(e - i);
            lane_front({toks.begin() + long(i), toks.begin() + long(e)}, {before.begin() + long(i), before.begin() + long(e)});
            for (auto& s : r) {
                const Block& b = s.mtp;
                write_mix(s, true, nullptr, nullptr, nullptr, {read_of(b.attn_read, b.attn_norm, s.h)});
                gemv(s, true, s.h, {{b.k, s.kf, mk::kHeadDim}, {b.v, s.vf, mk::kHeadDim}, {b.idx_k, s.ikf, mk::kIdxDim}});
                s.q.dispatch(s.k.layernorm, mk::LayerNormArgs{s.ikf, b.kn_w, b.kn_b, s.ikn, mk::kIdxDim, 1e-6f}, true, M);
                for (uint32_t t = 0; t < M; ++t) {
                    const vm::LaneRow& w = rows[i + t];
                    if (w.lane >= lanes || w.pos >= ctx_rows) die("MTP context capacity exceeded");
#ifdef M5N_PACKED
                    const uint32_t row = w.lane * pitch + w.pos % ring;
#else
                    const uint32_t row = w.lane * ctx_rows + w.pos;
#endif
                    s.q.dispatch(s.k.kv_append, mk::KvAppendArgs{s.kf + size_t(t) * mk::kHeadDim, s.vf + size_t(t) * mk::kHeadDim, b.kv, row}, false, 4, 1, 1, 64);
                }
                for (uint32_t t = 0; t < M; ++t) {  // writes the key cache; its query outputs are scratch
                    const vm::LaneRow& w = rows[i + t];
                    s.q.dispatch(s.k.idx_prep,
                                 mk::IdxPrepArgs{s.ikn + size_t(t) * mk::kIdxDim, s.iqf, s.wp, b.ikey,
                                                 s.iqrow + size_t(t) * mk::kIdxHeads * mk::kIqueryRow,
#ifdef M5N_PACKED
                                                 s.iw + size_t(t) * mk::kIdxHeads, w.lane * pitch + w.pos % ring},
                                 !t, 1);
#else
                                                 s.iw + size_t(t) * mk::kIdxHeads, w.lane * ctx_rows + w.pos},
                                 !t, 1);
#endif
                }
            }
        }
    }
