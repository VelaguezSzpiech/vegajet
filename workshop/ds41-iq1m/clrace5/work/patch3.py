S='/srv/dev/projects/ds41-iq1m/clrace5/src/core/'
def sub(f,a,b,n=1):
    t=open(S+f).read(); assert t.count(a)==n,(f,a[:70],t.count(a)); open(S+f,'w').write(t.replace(a,b))
# switches
f='ds41_iq1m_switches.hpp'
sub(f,'''    kDenseR64    = Mask(1) << 40,''','''    kDnPub       = Mask(1) << 43, // one row, with downrows: Down writes its rows to card 0's mailbox and signals them itself, new_win with it
    kWaitCopy    = Mask(1) << 44, // one row: cards 1 and 2 copy y inside the launch that waits for it
    kListWait    = Mask(1) << 45, // one row: a group beside the shared Down waits for the host's list of routed experts and copies it
    kDenseR64    = Mask(1) << 40,''')
sub(f,'''    {"r64", kDenseR64, nullptr},''','''    {"r64", kDenseR64, nullptr},
    {"dnpub", kDnPub, nullptr},             {"waitcopy", kWaitCopy, nullptr},
    {"listwait", kListWait, nullptr},''')
sub('ds41_iq1m_module_check.hpp','{flowsw::kRow1Pairs, "vj_ds41_iq1m_dense_q5k_row1_oaob_f32"}','''{flowsw::kDnPub, "vj_ds41_iq1m_down_row1_pub_f32_iq1s"},  {flowsw::kDnPub, "vj_ds41_iq1m_down_row1_pub_f32_iq1m"},
    {flowsw::kDnPub, "vj_ds41_iq1m_down_row1_pub_f32_iq2xs"}, {flowsw::kWaitCopy, "vj_ds41_iq1m_p2p_wait_copy"},
    {flowsw::kListWait, "vj_ds41_iq1m_dense_q5k_row1_list"},
    {flowsw::kRow1Pairs, "vj_ds41_iq1m_dense_q5k_row1_oaob_f32"}''')
# flow layout + shared expert
f='ds41_iq1m_flow_m6.hpp'
sub(f,'''    // Stateless 1-rank 6-row shared expert builder (writes y_f32_va with y_stride = 5248).
''','''    // Launches of the feed-forward half that only move data, folded into a neighbour (one row).
    struct FfnEnds {
        vjwaitcopy::Args y{};     // switch waitcopy, cards 1 and 2: replaces p2p_wait_m6 and the copy of y
        vjwaitcopy::Args list{};  // switch listwait: copied beside the shared Down
    };
    // The shared Down with one more group for the list; false: this shape has no partition mode.
    template <class EnqueueKernel>
    static bool launch_down_list(EnqueueKernel& launch, const ds41_iq1m_dense_abi::DenseF32Args& a, const vjwaitcopy::Args& list) {
        auto with_group = [&](const char* name, uint32_t gx, uint32_t gy, const ds41_iq1m_dense_abi::DenseF32Args& d, uint32_t block = 256u) {
            if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_row1_f32") || gy != 1u || !(d.add_to_out & 2u) || (d.add_to_out >> 8) * block != gx) return false;
            return launch("vj_ds41_iq1m_dense_q5k_row1_list", gx + block, 1u, ds41_iq1m_dense_abi::DenseF32ListArgs{d, list}, block);
        };
        return launch_q5k_wide(with_group, a);
    }

    // Stateless 1-rank 6-row shared expert builder (writes y_f32_va with y_stride = 5248).
''')
sub(f,'''                                    bool router_use_k4 = false) {
        if (r >= 3u || !m || m > FlowM6Layout::kMaxTokens || !op.valid()) return false;
''','''                                    bool router_use_k4 = false, const FfnEnds* ends = nullptr) {
        if (r >= 3u || !m || m > FlowM6Layout::kMaxTokens || !op.valid()) return false;
        if (ends && (ends->y.flag || ends->list.flag) && !dense_m1(m)) return false;
''')
sub(f,'''            sys_acq(true);
            bool ok = copy(x_f32_va, src_va, uint64_t(m) * FlowM6Layout::kDim * 4u);
            sys_acq(false);
            if (!ok) return false;
''','''            if (ends && ends->y.flag) {
                vjwaitcopy::Args y = ends->y;
                y.dst = x_f32_va; y.src = src_va; y.n_u4 = FlowM6Layout::kDim / 4u;
                if (!launch("vj_ds41_iq1m_p2p_wait_copy", 256u, 1u, y)) return false;
            } else {
                sys_acq(true);
                bool ok = copy(x_f32_va, src_va, uint64_t(m) * FlowM6Layout::kDim * 4u);
                sys_acq(false);
                if (!ok) return false;
            }
''')
sub(f,'''            if (!launch_q5k_wide(launch, shared_down_args(op, ea_f32_va, y_f32_va, m))) return false;
''','''            const auto dn1 = shared_down_args(op, ea_f32_va, y_f32_va, m);
            if (ends && ends->list.flag ? !launch_down_list(launch, dn1, ends->list) : !launch_q5k_wide(launch, dn1)) return false;
''')
t=open(S+f).read(); i=t.index('static constexpr uint32_t kStageHostReadyOff'); j=t.rindex('\n',0,i)
t=t[:j]+'''
    // Switch listwait: epoch word of each card behind its table of routed experts (last 64 bytes of the hot table's slot).
    static constexpr uint32_t kListSlotStride = 16384u;
    static constexpr uint64_t list_flag_off(uint32_t rank) { return kStageRequiredBytes + (2ull * rank + 1ull) * kListSlotStride - 64ull; }'''+t[j:]
open(S+f,'w').write(t)
# m6_step: Down with publish
f='ds41_iq1m_m6_step.hpp'
sub(f,'''    uint64_t down_part_va = 0; // for one token: FlowM6RankWsLayout::down_part
''','''    uint64_t down_part_va = 0; // for one token: FlowM6RankWsLayout::down_part
    ds41_iq1m_abi::IqDownRow1PubArgs down_pub{}; // switch dnpub: mail != 0 = this Down also publishes (d is filled at the launch)
''')
sub(f,'''                return launch(down_row1_symbol(phase.down_type), 60u * 1024u, 1u, one, 1024u);
''','''                if (buf.down_pub.mail) {
                    ds41_iq1m_abi::IqDownRow1PubArgs pub = buf.down_pub;
                    pub.d = one;
                    ++down_rows_seen.pub;
                    return launch(down_row1_symbol(phase.down_type, true), 60u * 1024u, 1u, pub, 1024u);
                }
                return launch(down_row1_symbol(phase.down_type), 60u * 1024u, 1u, one, 1024u);
''')
sub(f,'''        if (buf.down_rows && (m == 1u ?''','''        if (buf.down_pub.mail) return false; // the caller has left out the publish launch
        if (buf.down_rows && (m == 1u ?''')
sub(f,'''    static const char* down_row1_symbol(uint32_t type) {
''','''    static const char* down_row1_symbol(uint32_t type, bool pub = false) {
        if (pub) return type == uint32_t(GgmlType::IQ1_S) ? "vj_ds41_iq1m_down_row1_pub_f32_iq1s" : type == uint32_t(GgmlType::IQ1_M) ? "vj_ds41_iq1m_down_row1_pub_f32_iq1m"
             : type == uint32_t(GgmlType::IQ2_XS) ? "vj_ds41_iq1m_down_row1_pub_f32_iq2xs" : nullptr;
''')
sub(f,'struct DownRowsSeen { uint32_t rows, old, row1, told; };','struct DownRowsSeen { uint32_t rows, old, row1, told, pub; };')
# backend
f='ds41_iq1m_kfd_backend.cpp'
sub(f,'''            "vj_ds41_iq1m_down_row1_f32_iq1m.hsaco", "vj_ds41_iq1m_down_row1_f32_iq2xs.hsaco",
''','''            "vj_ds41_iq1m_down_row1_f32_iq1m.hsaco", "vj_ds41_iq1m_down_row1_f32_iq2xs.hsaco",
            "vj_ds41_iq1m_down_row1_pub_f32_iq1s.hsaco", "vj_ds41_iq1m_down_row1_pub_f32_iq1m.hsaco",
            "vj_ds41_iq1m_down_row1_pub_f32_iq2xs.hsaco",
''')
sub(f,'''    std::memset(hp + FlowM6Layout::kStageHostReadyOff, 0, 64u);
    __atomic_thread_fence(__ATOMIC_RELEASE);
''','''    std::memset(hp + FlowM6Layout::kStageHostReadyOff, 0, 64u);
    clear_list_flags();
    __atomic_thread_fence(__ATOMIC_RELEASE);
''',2)
sub(f,'''    const uint32_t ep_ffn_done = ++flow6_p2p_epoch_;
    const uint32_t n_u4 = m_tokens''','''    const bool down_pub = flow6_down_pub_epoch_ != 0u; // the routed Down launches of all three cards publish themselves
    const uint32_t ep_ffn_done = down_pub ? flow6_down_pub_epoch_ : ++flow6_p2p_epoch_;
    flow6_down_pub_epoch_ = 0u;
    const uint32_t n_u4 = m_tokens''')
sub(f,'''    for (uint32_t r = 0; r < kTpWorld; ++r) {
        const uint64_t rank_dst = flow6_mail_.va + uint64_t(r) * vjiqpost6::kMailRankBytes;
        const uint64_t flag_va = (r == 0u) ? 0ull''','''    for (uint32_t r = 0; r < kTpWorld && !down_pub; ++r) {
        const uint64_t rank_dst = flow6_mail_.va + uint64_t(r) * vjiqpost6::kMailRankBytes;
        const uint64_t flag_va = (r == 0u) ? 0ull''')
sub(f,'''bool KfdTp3Backend::flow_m6_ffn_wait(uint32_t rank) {''','''bool KfdTp3Backend::flow_m6_down_pub_begin(uint32_t m_tokens, uint64_t new_win_dst_va, ds41_iq1m_abi::IqDownRow1PubArgs out[kTpWorld]) {
    if (!flow_m6_enabled() || !flow_m6_interlayer_pipe_enabled() || m_tokens != 1u || flow6_.m_tokens != 1u || flow6_down_pub_epoch_) return false;
    for (uint32_t r = 0; r < kTpWorld; ++r)
        if (!flow6_.can_push(r)) return false;
    flow6_down_pub_epoch_ = ++flow6_p2p_epoch_;
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        out[r] = {};
        out[r].mail = flow6_mail_.va + uint64_t(r) * vjiqpost6::kMailRankBytes;
        if (r) {
            out[r].flag_va = vjiqp2p6::slot_va(flow6_p2p_flags_va_, r == 1u ? vjiqp2p6::kSlotR1FfnDone : vjiqp2p6::kSlotR2FfnDone);
            out[r].arrive_va = flow6_ws_layout_[r].csa_status + 48ull; // the counter gtt_pub_m6 uses otherwise
            out[r].epoch = flow6_down_pub_epoch_;
        } else if (new_win_dst_va) {
            out[r].win_src = flow6_layout_.new_win;
            out[r].win_dst = new_win_dst_va;
        }
    }
    return true;
}

void KfdTp3Backend::clear_list_flags() {
    if (host_stage_.host_ptr && host_stage_.size >= FlowM6Layout::list_flag_off(kTpWorld - 1u) + 64u)
        for (uint32_t r = 0; r < kTpWorld; ++r) std::memset(static_cast<uint8_t*>(host_stage_.host_ptr) + FlowM6Layout::list_flag_off(r), 0, 64u);
    flow6_list_epoch_ = 0u;
}

// The tables of all cards are written (or will never be: then the cards must not wait for them until the time limit).
bool KfdTp3Backend::flow_m6_release_lists() {
    const uint32_t ep = flow6_list_epoch_;
    if (!ep) return false;
    flow6_list_epoch_ = 0u;
    for (uint32_t r = 0; r < kTpWorld; ++r)
        __atomic_store_n(reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(host_stage_.host_ptr) + FlowM6Layout::list_flag_off(r)), ep, __ATOMIC_RELEASE);
    return true;
}

bool KfdTp3Backend::flow_m6_ffn_wait(uint32_t rank) {''')
f='ds41_iq1m_kfd_backend.hpp'
sub(f,'''    bool flow_m6_ffn_finish_push_async(uint32_t m_tokens, uint64_t new_win_dst_va = 0ull);
''','''    bool flow_m6_ffn_finish_push_async(uint32_t m_tokens, uint64_t new_win_dst_va = 0ull);
    // Switch dnpub: publish arguments for the Down launches of all three cards; the next finish_push_async then launches no publish.
    bool flow_m6_down_pub_begin(uint32_t m_tokens, uint64_t new_win_dst_va, ds41_iq1m_abi::IqDownRow1PubArgs out[kTpWorld]);
    // Switch listwait: true once per layer whose shared Down waits for the table of routed experts; lets the cards read it.
    bool flow_m6_release_lists();
    bool flow_m6_list_pending() const { return flow6_list_epoch_ != 0u; }
    uint64_t flow_m6_list_dst(uint32_t rank) const { return scratch_[rank].ed_f32; }
''')
sub(f,'''    uint32_t flow6_pending_ffn_done_epoch_ = 0;
''','''    uint32_t flow6_pending_ffn_done_epoch_ = 0;
    uint32_t flow6_down_pub_epoch_ = 0; // set between flow_m6_down_pub_begin and flow_m6_ffn_finish_push_async
    uint32_t flow6_list_epoch_ = 0;     // the cards wait for this epoch in list_flag_off(rank)
    void clear_list_flags();
''')
f='ds41_iq1m_kfd_backend.hpp'
sub(f,'''        vjstate::RouterArgs* state_router = nullptr;
    };''','''        vjstate::RouterArgs* state_router = nullptr;
        vjwaitcopy::Args* wait_y[kTpWorld]{};    // switch waitcopy
        vjwaitcopy::Args* wait_list[kTpWorld]{}; // switch listwait
    };''')
f='ds41_iq1m_kfd_backend.cpp'
sub(f,'''    const bool has_pipe_wait = was_pipelined && pipe_wait_ep != 0u && consume_post;
''','''    const bool has_pipe_wait = was_pipelined && pipe_wait_ep != 0u && consume_post;
    // Launches of the feed-forward half that only move data (switches waitcopy, listwait).
    FlowM6Dispatch::FfnEnds ends[kTpWorld]{};
    const bool wait_copy = m == 1u && flowsw::on(flowsw::kWaitCopy), list_wait = m == 1u && flowsw::on(flowsw::kListWait);
    if (list_wait && host_stage_.size < FlowM6Layout::list_flag_off(kTpWorld - 1u) + 64u) return fail_drain("listwait: host stage too small");
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        if (wait_copy && r) ends[r].y = {vjiqp2p6::slot_va(flow6_p2p_flags_va_, vjiqp2p6::kSlotFfnIn), abort_va, 0ull, 0ull, ep_ffn_y, 0u};
        if (list_wait) {
            const uint64_t table = host_stage_.va + FlowM6Layout::list_flag_off(r) + 64ull - FlowM6Layout::kListSlotStride;
            ends[r].list = {host_stage_.va + FlowM6Layout::list_flag_off(r), abort_va, flow_m6_list_dst(r), table, ep_ffn_in, FlowM6Layout::kListBytes / 16u};
        }
    }
    flow6_list_epoch_ = list_wait ? ep_ffn_in : 0u;
''')
sub('ds41_iq1m_flow_m6.hpp','    static constexpr uint32_t kListSlotStride = 16384u;\n','    static constexpr uint32_t kListSlotStride = 16384u, kListBytes = 7168u;\n')
sub(f,'''            if ((!ob_local && !launch("vj_ds41_iq1m_p2p_pub_m6", 256u, 1u, p_done)) ||
                !launch("vj_ds41_iq1m_p2p_wait_m6", 256u, 1u, w_ffn) ||
                !FlowM6Dispatch::enqueue_rank_shared(r, flow6_layout_, scratch_[r].x_f32,''','''            if ((!ob_local && !launch("vj_ds41_iq1m_p2p_pub_m6", 256u, 1u, p_done)) ||
                (!ends[r].y.flag && !launch("vj_ds41_iq1m_p2p_wait_m6", 256u, 1u, w_ffn)) ||
                !FlowM6Dispatch::enqueue_rank_shared(r, flow6_layout_, scratch_[r].x_f32,''',1)
sub(f,'''                                                     do_router_r && flow6_bf16_k4_m6_))
                return fail_drain("r1/2 shared");
        }

        // Enqueue Rank 0.
        {
            auto copy = make_c(0u);''','''                                                     do_router_r && flow6_bf16_k4_m6_, &ends[r]))
                return fail_drain("r1/2 shared");
        }

        // Enqueue Rank 0.
        {
            auto copy = make_c(0u);''')
t=open(S+f).read(); a='''                                                     use_split_y ? &ffn_mix_args : nullptr))
                return fail_drain("rank0 router/shared");'''
print('rank0 shared sites',t.count(a)); i=t.index(a)
t=t[:i]+'''                                                     use_split_y ? &ffn_mix_args : nullptr,
                                                     0ull, 0ull, false, 0ull, 0u, 0ull, false, &ends[0]))
                return fail_drain("rank0 router/shared");'''+t[i+len(a):]
open(S+f,'w').write(t)
sub(f,'''            if (entry.r0_pub_ffn) entry.r0_pub_ffn->epoch = ep_ffn_y;
''','''            if (entry.r0_pub_ffn) entry.r0_pub_ffn->epoch = ep_ffn_y;
            for (uint32_t r = 0u; r < kTpWorld; ++r) {
                if (entry.wait_y[r]) entry.wait_y[r]->epoch = ep_ffn_y;
                if (entry.wait_list[r]) entry.wait_list[r]->epoch = ep_ffn_in;
            }
''')
sub(f,'''                    const auto& kc = flow6_k_[r];
                    if (k == kc.state_router &&''','''                    const auto& kc = flow6_k_[r];
                    if (std::strcmp(name, "vj_ds41_iq1m_p2p_wait_copy") == 0) entry.wait_y[r] = static_cast<vjwaitcopy::Args*>(ka_h);
                    if (std::strcmp(name, "vj_ds41_iq1m_dense_q5k_row1_list") == 0)
                        entry.wait_list[r] = &static_cast<ds41_iq1m_dense_abi::DenseF32ListArgs*>(ka_h)->list;
                    if (k == kc.state_router &&''')
# fail_drain of the chain lets go of waiting groups
sub(f,'''        std::fprintf(stderr, "flow_m6_chain_to_router fail_drain m=%u: %s\\n", m, why);
''','''        std::fprintf(stderr, "flow_m6_chain_to_router fail_drain m=%u: %s\\n", m, why);
        (void)flow_m6_release_lists();
''')
# host side
f='ds41_iq1m_prefill_m6.hpp'
_all=open(S+f).read(); _cut=_all.index('    static bool ffn_flow_m6('); _head=_all[:_cut]
def sub(f,a,b,n=1):
    if f!='ds41_iq1m_prefill_m6.hpp': raise SystemExit(f)
    t=open(S+f).read(); c=t.index('    static bool ffn_flow_m6('); h,q=t[:c],t[c:]
    if q.count(a)==n: q=q.replace(a,b)
    else:
        assert q.count(a)==0 and h.count(a)==n,(a[:70],h.count(a),q.count(a)); h=h.replace(a,b)
    open(S+f,'w').write(h+q)
sub(f,'''        auto abort_chain = [&]() -> bool {
            if (chain_open) {
''','''        auto abort_chain = [&]() -> bool {
            if (chain_open) {
                (void)call_release_lists(b, 0);
''')
sub(f,'''    template <class B>
    static auto call_memcpy_fast(''','''    // Switches listwait and dnpub (real backend only).
    template <class B>
    static auto call_release_lists(B& b, int) -> decltype(b.flow_m6_release_lists()) { return b.flow_m6_release_lists(); }
    template <class B> static bool call_release_lists(B&, long) { return false; }
    template <class B>
    static auto call_list_pending(const B& b, int) -> decltype(b.flow_m6_list_pending()) { return b.flow_m6_list_pending(); }
    template <class B> static bool call_list_pending(const B&, long) { return false; }
    template <class B>
    static auto call_down_pub_begin(B& b, uint32_t n, uint64_t nw_dst, ds41_iq1m_abi::IqDownRow1PubArgs* out, int) -> decltype(b.flow_m6_down_pub_begin(n, nw_dst, out)) {
        return b.flow_m6_down_pub_begin(n, nw_dst, out);
    }
    template <class B> static bool call_down_pub_begin(B&, uint32_t, uint64_t, ds41_iq1m_abi::IqDownRow1PubArgs*, long) { return false; }
    static_assert(kFlowDescSlotStride == FlowM6Layout::kListSlotStride && kFlowDescBaseOff == FlowM6Layout::kStageRequiredBytes &&
                  kDescLutOff == FlowM6Layout::kListBytes && kFfnEdHotOff == 0u && kDescFullBytes <= kFlowDescSlotStride - 64u);

    template <class B>
    static auto call_memcpy_fast(''')
sub(f,'''        auto submit_hot = [&](const m6::M6Phase& hot, bool has_cold) -> bool {
            for (uint32_t r = 0; r < 3u; ++r) {
''','''        auto submit_hot = [&](const m6::M6Phase& hot, bool has_cold) -> bool {
            // Switch listwait: all tables first, then their epoch; the cards copy them while the launches below are queued.
            const bool list_mode = chain_open && call_list_pending(b, 0);
            if (list_mode && hot.n_tasks)
                for (uint32_t r = 0; r < 3u; ++r)
                    if (!pack_desc(static_cast<uint8_t*>(b.host_stage_.host_ptr) + kFlowDescBaseOff + (r * 2u) * kFlowDescSlotStride, hot, r)) return false;
            const bool list_sent = list_mode && call_release_lists(b, 0);
            if (list_sent && (hot.split_gu_down || lut_layer)) return false; // tables longer than the group copies
            // Switch dnpub: only when all three Down launches of this layer are the last ones and have the one-row kernel.
            ds41_iq1m_abi::IqDownRow1PubArgs down_pub[3]{};
            if (n == 1u && !has_cold && chain_open && pipe_next && hot.n_tasks && mode == m6::M6RoutedMode::PureM6 && !hot.split_gu_down && !lut_layer &&
                flowsw::on(flowsw::kDnPub) && flowsw::on(flowsw::kDownRows) && !planar::enabled() &&
                b.host_stage_.size >= kFlowNewWinD2hOff + uint64_t(layer + 1u) * kFlowNewWinLayerStride) {
                bool fits = true;
                for (uint32_t r = 0; r < 3u; ++r) fits = fits && b.flow6_ws_layout_[r].down_part && m6::M6FfnStep::down_row1_fits(hot, r, n);
                if (fits) (void)call_down_pub_begin(b, n, b.host_stage_.va + kFlowNewWinD2hOff + uint64_t(layer) * kFlowNewWinLayerStride, down_pub, 0);
            }
            for (uint32_t r = 0; r < 3u; ++r) {
''')
sub(f,'''                    auto* dst = static_cast<uint8_t*>(b.host_stage_.host_ptr) + hoff;
                    if (!pack_desc(dst, hot, r)) return false;
                    __atomic_thread_fence(__ATOMIC_RELEASE);
''','''                    auto* dst = static_cast<uint8_t*>(b.host_stage_.host_ptr) + hoff;
                    if (!list_sent && !pack_desc(dst, hot, r)) return false;
                    __atomic_thread_fence(__ATOMIC_RELEASE);
''')
sub(f,'''                    if (!direct && !call_desc_copy(b, r, chain_open, desc_va, b.host_stage_.va + hoff,
                                                   copy_bytes, 0))
                        return false;
                    auto launch = [&](const char* name, uint32_t gx, uint32_t gy, const auto& args,
                                      uint32_t block = 256u) {''','''                    if (!direct && !list_sent && !call_desc_copy(b, r, chain_open, desc_va, b.host_stage_.va + hoff,
                                                                 copy_bytes, 0))
                        return false;
                    auto launch = [&](const char* name, uint32_t gx, uint32_t gy, const auto& args,
                                      uint32_t block = 256u) {''')
sub(f,'''                    const auto buf = make_bufs(r, desc_va);
                    if (!m6::M6FfnStep::enqueue_routed_mode(''','''                    auto buf = make_bufs(r, desc_va);
                    buf.down_pub = down_pub[r];
                    if (!m6::M6FfnStep::enqueue_routed_mode(''')
sub(f,'''        auto drain = [&]() -> bool {
            bool ok = true;
''','''        auto drain = [&]() -> bool {
            bool ok = true;
            (void)call_release_lists(b, 0);
''')
sub(f,'if (std::getenv("VJ_IQ_SKIP_ROUTED")) return finish_and_wait();','if (std::getenv("VJ_IQ_SKIP_ROUTED")) { (void)call_release_lists(b, 0); return finish_and_wait(); }')
sub(f,'''            std::fprintf(stderr, "DOWN_ROWS ran launches=%u one row=%u old kernel=%u switch=downrows\\n", seen.rows, seen.row1, seen.old);
''','''            std::fprintf(stderr, "DOWN_ROWS ran launches=%u one row=%u old kernel=%u switch=downrows\\n", seen.rows, seen.row1, seen.old);
        }
        if (layer + 1u == kLayers && n == 1u && seen.pub && !(seen.told & 4u)) {
            seen.told |= 4u;
            std::fprintf(stderr, "DOWN_PUB ran launches=%u switch=dnpub\\n", seen.pub);
''')
