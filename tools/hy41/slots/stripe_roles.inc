// SPDX-License-Identifier: AGPL-3.0-only
// Included inside LayerStripes. The physical state follows a slot across a
// row compaction. All transient workspaces follow the actual launch row.
// Seal both maps once, before reading any prompt or accepting any command.
private:
    struct Frozen {
        StepBuffers b{};
        far::Buffers f{};
        uint64_t inputs{}, tmp{}, done{}, qd{}, part{};
        bool ready = false;
    };
    Frozen pinned_[kCards][width]{};
    static constexpr uint64_t offset_ = (kRowsInboxBytes + 4095u) & ~4095ull;
    static constexpr uint64_t block_ = 4ull << 20;
    static constexpr uint64_t tiles_ = key_row((context - 1u) / kPool) + 1u;
    std::map<uint64_t,uint64_t> restricted_;

    static void need(bool ok, const char* text) {
        if (!ok) throw std::invalid_argument(text);
    }
    template<class T> static T read(const Launch& x) {
        T a;
        need(x.bytes == sizeof a, "invalid private cache ABI");
        std::memcpy(&a,x.ka,sizeof a);
        return a;
    }
    void protect(uint64_t a, uint64_t n) {
        need(a && n && a <= UINT64_MAX - n, "invalid packed span");
        auto it = restricted_.lower_bound(a);
        need((it == restricted_.end() || a+n <= it->first) &&
             (it == restricted_.begin() || std::prev(it)->second <= a), "overlapping packed span");
        restricted_.emplace_hint(it,a,a+n);
    }
    // Even for opcodes that are patched or merged after their ordinary span
    // check, no aligned GPU pointer to a packed BO may be introduced outside
    // the two designated KA fields. SynthGuard also checks typed extents and
    // excludes mapped BOs from all ordinary span lookups, including copies.
    void deny_other_packed(const Launch& x) const {
        need(x.kernel && x.bytes && x.bytes <= sizeof x.ka, "invalid merged launch");
        const std::string_view name(x.kernel);
        static_assert(offsetof(far::PackKA,packed) == offsetof(far::GatherKA,packed));
        const bool endpoint = name == "vj_hy41_far_pack" || name == "vj_hy41_far_gather";
        // A pair of uint32 scalars is not an address. In particular
        // (n=172, own=518) decodes to 0x206000000ac on a little-endian host,
        // inside a valid packed BO in the allocator replay. Scan all pointer
        // fields up to the scalar tail. The typed checks below still verify
        // the size, positions and layout of each of these launches.
        size_t end=x.bytes;
        if (name=="vj_hy41_stripe_query" || name=="vj_hy41_stripe_scan")
            end=offsetof(attn::IndexScanKA,n);
        else if (name=="vj_hy41_far_merge") end=offsetof(attn::IndexMergeKA,own);
        else if (name=="vj_hy41_far_store") end=offsetof(far::StoreKA,pos);
        else if (name=="vj_hy41_far_pack") end=offsetof(far::PackKA,pos);
        else if (name=="vj_hy41_far_gather") end=offsetof(far::GatherKA,format);
        else if (name=="vj_hy41_lin_qk" || name=="vj_hy41_lin_qk_t") end=offsetof(LinQkKA,nh);
        else if (is_lin_core(x.kernel)) end=offsetof(BesideKA,pos);
        need(end<=x.bytes,"truncated private kernel pointer fields");
        for (size_t j=0; j+8<=end; j+=8) {
            if (endpoint && j==offsetof(far::PackKA,packed)) continue;
            if (is_lin_core(x.kernel) &&
                ((j>=offsetof(BesideKA,nh) && j<offsetof(BesideKA,gate_w)) ||
                 j==offsetof(BesideKA,gate_tiles))) continue;
            uint64_t va;
            std::memcpy(&va,x.ka+j,8);
            if (va < restricted_.begin()->first || va >= restricted_.rbegin()->second) continue;
            auto it = restricted_.upper_bound(va);
            need(it == restricted_.begin() || va >= std::prev(it)->second, "unexpected access to packed BO");
        }
    }
    // Derive layer and byte count from the frozen source and destination,
    // never from a caller's CopyKA. Compare the entire sequence, including
    // skipped nonowners, before launching even its first copy.
    template<class Emit>
    void visit_copy(uint32_t c, uint32_t m, uint32_t rows, Emit emit) const {
        need(c<kCards && m && m<width && !failed_ && pinned_[c][0].ready &&
             pinned_[c][m].ready && rows>kTopPositions && rows<=context, "invalid prefill binding");
        const auto& src=pinned_[c][0];
        const auto& dst=pinned_[c][m];
        std::map<std::string_view,uint32_t> next;
        const NativeState layout(context);
        need(layout.walk(rows,c,[&](NativeSpan s) {
            const auto one = [&](const uint64_t* from, const uint64_t* to, bool packed=false) {
                auto& l=next[s.kind];
                while (l<kLayers && !from[l] && !to[l]) ++l;
                if (l==kLayers || !from[l] || !to[l] || !s.bytes || s.bytes%4 ||
                    std::max(from[l],to[l])>UINT64_MAX-s.bytes) return false;
                for (uint64_t at=0;at<s.bytes;) {
                    const auto n=std::min(block_,s.bytes-at);
                    emit(CopyKA{to[l]+at,from[l]+at,n/4},!packed || owner(m,l)==c,packed);
                    at+=n;
                }
                ++l;
                return true;
            };
            if (s.kind=="window") return one(src.b.window,dst.b.window);
            if (s.kind=="sparse") return one(src.b.sparse,dst.b.sparse);
            if (s.kind=="raw") return one(src.b.raw,dst.b.raw);
            if (s.kind=="keys") return one(src.b.keys,dst.b.keys);
            if (s.kind=="screen") return one(src.b.screen,dst.b.screen);
            if (s.kind=="far packed") return one(src.f.packed,dst.f.packed,true);
            return false;
        }),"invalid frozen copy layout");
    }

public:
    void remember(uint32_t c, uint32_t m, const StepBuffers& b, const far::Buffers& f,
                  uint64_t inputs, uint64_t tmp, uint64_t done, uint64_t qd, uint64_t part) {
        need(c<kCards && m<width && registered_[c] && !failed_ && !pinned_[c][m].ready &&
             (!m || (bound_[c][m] && pinned_[c][0].ready)) && b.capacity==context &&
             f.context==context && f.format==format && b.inbox && b.status && b.ik &&
             b.inbox<=UINT64_MAX-offset_-far::kInboxBytes && inputs && tmp && done && qd && part,
             "invalid private role binding");
        failed_=true;
        // Scratch has a 16-byte row stride. Shared cache allocations use 256.
        const auto pin = [&](uint64_t a, uint64_t n) {
            need(a%16==0 && !overlaps(a,n),"invalid transient private span");
            auto it=locals_.lower_bound(a);
            need((it==locals_.end() || a+n<=it->first) &&
                 (it==locals_.begin() || std::prev(it)->second<=a),"private scratch alias");
            locals_.emplace_hint(it,a,a+n);
        };
        pin(f.sel,(kTopPools+2u)*4u);
        pin(f.iw,kIdxHeads*4u);
        pin(f.scan_list,far::kListBytes);
        pin(f.scan_sync,4u*attn::kISync);
        pin(f.scan_tmp,4u*attn::scan_tmp(tiles_));
        pin(b.ik,kIdxDim*4u);
        pin(inputs,sizeof(StepInputs));
        pin(tmp,kBesideTmpBytes);
        pin(done,kBesideDoneBytes);
        pin(qd,kLinQd*4u);
        pin(part,uint64_t(kMaxHeads)*kLinRow*4u);
        if (!m) keep_local(f.stage,far::kStageBytes);
        else need(f.stage==stage_[c][m],"private stage changed");
        uint64_t common=0;
        for (uint32_t l=0;l<kLayers;++l) {
            if (!is_sparse(l)) {
                if (!m) keep_local(b.window[l],kWindowRing*kCacheRowBytes);
                continue;
            }
            if (!m) {
                keep_local(b.sparse[l],uint64_t(kTopPools+3u)*kPool*kCacheRowBytes);
                keep_local(b.raw[l],kRawRing*512u);
                keep_local(b.keys[l],tiles_*kIdxDim*kIndexKeyBytes);
                keep_local(b.screen[l],tiles_*kScreenBytes);
                keep_local(f.packed[l],layer_bytes);
                protect(f.packed[l],layer_bytes);
            } else {
                need(f.packed[l]==home_[m][l],"wrong mapped packed binding");
                if (!c) protect(home_[m][l],layer_bytes);
            }
            if (far::draft_reads(l)) pin(f.region[l],far::kRegionBytes);
            else if (!common) { pin(f.region[l],far::kRegionBytes); common=f.region[l]; }
            else need(f.region[l]==common,"invalid transient region map");
        }
        pinned_[c][m]={b,f,inputs,tmp,done,qd,part,true};
        failed_=false;
    }

    struct CopyOp { CopyKA ka; bool packed; };
    std::vector<CopyOp> checked_copies(uint32_t c, uint32_t m, uint32_t rows,
                                       std::span<const CopyKA> plan) const {
        std::vector<CopyOp> out;
        size_t i=0;
        visit_copy(c,m,rows,[&](CopyKA expected, bool here, bool packed) {
            need(i<plan.size() && expected.src==plan[i].src && expected.dst==plan[i].dst &&
                 expected.words==plan[i].words,"prefill slot, layer, offset, or length changed");
            if (here) out.push_back({expected,packed});
            ++i;
        });
        need(i==plan.size(),"extra private copy");
        return out;
    }

    template<class Batch, class Lists, class Check, class Scalar>
    std::vector<uint8_t> route(const Batch& batch, Lists& lists, Check check, Scalar scalar) const {
        const auto active=batch.width();
        need(prepared_ && !failed_ && active && active<=width && !lists[0].empty(),
             "invalid striped target pass");
        if constexpr (requires { batch.layout; })
            need(active==width && batch.prefill() && batch.layout.context()==context &&
                 !batch.done(),"incomplete fixed-width batch");
        else need(batch.capacity()==width,"wrong streaming capacity");
        const size_t count=lists[0].size();
        std::array<uint32_t,width> slot{}, pos{};
        uint8_t seen=0;
        for (uint32_t r=0;r<active;++r) {
            if constexpr (requires { batch.slot(r); }) slot[r]=batch.slot(r);
            else slot[r]=r;
            pos[r]=batch.pos(r);
            need(slot[r]<width && !(seen & (1u<<slot[r])) && pos[r]>=kTopPositions &&
                 pos[r]<context,"invalid current physical slot or position");
            seen |= 1u<<slot[r];
        }
        for (uint32_t c=0;c<kCards;++c) {
            need(lists[c].size()==count,"uneven TP3 schedule");
            for (const auto& p:pinned_[c]) need(p.ready,"incomplete slot map");
        }

        // Every mutable site must occur once per active row and in dependency
        // order. Fused query is the only multi-row site in the sparse chain.
        enum Kind { qk, store, pack, query, scan, merge, gather, core, other };
        const auto kind=[](const char* k) {
            need(k!=nullptr,"null cache opcode");
            const std::string_view n(k);
            if (n=="vj_hy41_lin_qk" || n=="vj_hy41_lin_qk_t") return qk;
            if (is_lin_core(k)) return core;
            if (n=="vj_hy41_far_store") return store;
            if (n=="vj_hy41_far_pack") return pack;
            if (n=="vj_hy41_stripe_query" || n=="vj_hy41_far_query") return query;
            if (n=="vj_hy41_stripe_scan") return scan;
            if (n=="vj_hy41_far_merge") return merge;
            if (n=="vj_hy41_far_gather") return gather;
            need(!far::is_far_kernel(k),"unsupported private far opcode");
            return other;
        };
        uint8_t done[kLayers][other]{};
        uint32_t next_layer=0, prior_site=0;
        bool have_site=false;
        const uint8_t full=(1u<<active)-1;
        std::vector<uint8_t> fences(count);
        for (size_t i=0;i<count;++i) {
            const auto& q=lists[0][i];
            const auto op=kind(q.x.kernel);
            const uint32_t r=q.row, l=q.x.layer;
            for (uint32_t c=0;c<kCards;++c) {
                const auto& v=lists[c][i];
                deny_other_packed(v.x);
                need(op==kind(v.x.kernel) && (op==other || (v.row==r && v.rows==q.rows &&
                     v.x.layer==l && v.barrier==q.barrier && v.site==q.site &&
                     !std::strcmp(q.x.kernel,v.x.kernel))),"inconsistent rank-local site");
            }
            if (op==other) continue;
            const bool fused=std::string_view(q.x.kernel)=="vj_hy41_far_query";
            need(r<active && l<kLayers && (is_sparse(l) || op==qk || op==core) &&
                 (fused ? !r && q.rows==active : q.rows==1 && q.barrier),"invalid mutable site");
            const uint8_t bit=fused ? full : 1u<<r;
            need(l==next_layer && (fused || done[l][op]==(1u<<r)-1u) &&
                 (!have_site || (r ? q.site==prior_site : q.site>prior_site)),
                 "private cache operation moved before its producer");
            have_site=true;
            prior_site=q.site;
            need(!(done[l][op]&bit),"duplicate private cache operation");
            if (op!=qk) {
                const auto prior=is_sparse(l) ? unsigned(op)-1 : unsigned(qk);
                need(done[l][prior]==full,"producer missing before consumer");
            }
            if (op==gather && !done[l][op]) fences[i]=1;
            done[l][op]|=bit;
            if (op==core && done[l][op]==full) ++next_layer;
            uint32_t half=0;
            for (uint32_t h=0;h<l;++h) half^=is_sparse(h);
            for (uint32_t c=0;c<kCards;++c) {
                auto& x=lists[c][i].x;
                const uint32_t s=slot[r], p=pos[r];
                const auto& home=pinned_[c][s];
                const auto& row=pinned_[c][r];
                const auto& b=home.b;
                const auto& f=row.f;
                const auto box=[&](uint32_t card,uint32_t from) {
                    return pinned_[card][0].b.inbox+offset_+far::box(r,half,from);
                };
                // Independent mode preserves these scalar launches verbatim.
                // Bind even read-only inputs, per-layer weights, tags, offsets
                // and grids to the pre-merge cached list for this exact pass.
                const auto source=[&](uint32_t which)->const Launch& {
                    const auto& src=scalar(c,which,q.site);
                    need(src.kernel && !std::strcmp(src.kernel,x.kernel) && src.layer==l &&
                         src.bytes==x.bytes && src.gx*(fused ? active : 1u)==x.gx &&
                         src.gy==x.gy && src.block==x.block,"scalar cache grid changed");
                    return src;
                };
                if (!fused) {
                    need(!std::memcmp(x.ka,source(r).ka,x.bytes),"scalar cache arguments changed");
                } else {
                    auto expected=read<far::QueryKA>(source(0));
                    for (uint32_t j=1;j<active;++j) {
                        const auto a=read<far::QueryKA>(source(j));
                        need(a.proj==expected.proj && a.norm==expected.norm && a.qb==expected.qb,
                             "nonuniform query weights");
                        expected.row[j]=a.row[0];
                    }
                    need(!std::memcmp(&expected,x.ka,sizeof expected),"merged query rows changed");
                }
                if (op==qk) {
                    const auto a=read<LinQkKA>(x);
                    const auto rope=row.inputs+offsetof(StepInputs,rope)+
                                    (is_sparse(l) ? 0u : sizeof(StepInputs::rope[0]));
                    need(a.sparse==is_sparse(l) && a.cache==(is_sparse(l) ? home.f.stage : b.window[l]) &&
                         a.pos==(is_sparse(l) ? far::stage_pos(p,0) : p) &&
                         a.kv==row.b.kv && a.rope==rope && (!a.qa || a.qa==row.b.qa) &&
                         (!a.qr || a.qr==row.b.qr) &&
                         a.qd==row.qd && a.part==row.part,"invalid private QK site");
                } else if (op==core) {
                    const auto a=read<BesideKA>(x);
                    need(a.sparse==is_sparse(l) && a.cache==(is_sparse(l) ? f.region[l] : b.window[l]) &&
                         a.pos==(is_sparse(l) ? far::near_pos(p) : p) && a.tmp==row.tmp && a.done==row.done &&
                         !a.sel && !a.store,"invalid private attention site");
                } else if (op==store) {
                    const auto a=read<far::StoreKA>(x);
                    need(a.card==c && a.pos==p && a.rows==1 && a.raw==b.raw[l] && a.keys==b.keys[l] &&
                         a.screen==b.screen[l] && a.ik[0]==row.b.ik && a.reset[0]==f.scan_sync &&
                         a.pool_rope[0]==row.inputs+offsetof(StepInputs,pool_rope),"invalid private index write");
                } else if (op==pack) {
                    auto a=read<far::PackKA>(x);
                    need(a.rows==1 && !a.row && a.pos==p && a.format==format &&
                         a.packed==home.f.packed[l] && a.stage==home.f.stage,
                         "invalid packed writer");
                    if (s && owner(s,l)!=c) {
                        a.packed=scratch_[c][s][l];
                        a.pos=kTopPositions+a.pos%kPool;
                        std::memcpy(x.ka,&a,sizeof a);
                    }
                } else if (fused) {
                    const auto a=read<far::QueryKA>(x);
                    need(x.gx==active*kIdxHeads,"invalid query width");
                    for (uint32_t j=0;j<active;++j)
                        need(a.row[j].tmp==pinned_[c][j].f.scan_tmp,"wrong private query scratch");
                } else if (op==query || op==scan) {
                    const auto a=read<attn::IndexScanKA>(x);
                    const auto part=attn::scan_part(p/kPool,c);
                    need(a.card==c && a.own==p/kPool && a.keys==b.keys[l] && a.screen==b.screen[l] &&
                         a.w==f.iw && a.tmp==f.scan_tmp && a.sync==f.scan_sync && a.list==f.scan_list &&
                         a.n==part.n && a.t0==part.t0 && a.n0==part.n0 && a.t1==part.t1 &&
                         !a.epoch && !a.sel && !a.sel_flag,"invalid private scan");
                    for (uint32_t j=0;j<kCards;++j) if (j!=c)
                        need(a.tx[j-(j>c)]==box(j,c),"invalid private send");
                } else if (op==merge) {
                    const auto a=read<attn::IndexMergeKA>(x);
                    need(a.card==c && a.own==p/kPool && a.list==f.scan_list && a.sel==f.sel &&
                         a.status==row.b.status && !a.sel_flag && !a.epoch,"invalid private merge");
                    for (uint32_t j=0;j<kCards;++j) if (j!=c)
                        need(a.rx[j-(j>c)]==box(c,j),"invalid private receive");
                } else {
                    const auto a=read<far::GatherKA>(x);
                    need(a.format==format && a.pools==far::pools(context) && a.home==b.sparse[l] &&
                         a.packed==home.f.packed[l] && a.sel==f.sel && a.region==f.region[l],
                         "wrong private gather endpoint");
                }
                if (op==pack || op==gather || far::is_far_kernel(x.kernel)) check(c,x);
            }
        }
        for (uint32_t l=0;l<kLayers;++l) need(done[l][core]==full,"incomplete private target graph");
        return fences;
    }
