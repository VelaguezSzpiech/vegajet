// SPDX-License-Identifier: AGPL-3.0-only
// Part of Engine. Two idle conversations may rest in system RAM. Only
// driver-pinned staging buffers touch the devices. All copies are synchronous
// with an empty queue, and only a complete checkpoint becomes searchable.
    using Resting = vm::SavedPages;
    vm::PrefixFile snapshot;
    vm::SessionDisk<vm::PrefixFile> session_disk;
    bool wide_verify = false;
#ifdef M5N_COW
    bool archive_locked=false, archive_loaded=false;
    static constexpr uint32_t shared_rows=249856;
#else
    static constexpr uint32_t shared_rows=0;
#endif
    static constexpr uint32_t boundary = 249984;
    bool retain = false, share_prefix = false;
    // A resumed parked state runs in FP32, but the prior quantization is
    // lossy. Never seed an exact checkpoint or fork with such a history.
    bool resting_int8 = false;
    uint32_t resting_ttl_sec = 0;
    using RestClock = std::chrono::steady_clock;
    std::array<RestClock::time_point, vm::kLaneMaxLanes> protect_until{};
    std::array<bool, vm::kLaneMaxLanes> approximate{};
    std::array<uint32_t, vm::kLaneMaxLanes> exact_rows{};
    void touch_resting(uint32_t l) {
        if (resting_ttl_sec)
            protect_until[l] = RestClock::now() + std::chrono::seconds(resting_ttl_sec);
    }
    vm::ResidentPrefix common;
    bool shares_common(const vm::ResidentPrefix& p) const {
        return !common.tokens.empty() && p.tokens.size() >= common.tokens.size() &&
               std::equal(common.tokens.begin(), common.tokens.end(), p.tokens.begin());
    }
    // Preserve the recurrent checkpoint when independent tails advance.
    // The prefix KV remains in place on every descendant lane.
    void anchor(uint32_t src) {
        if (approximate[src] || shares_common(resident[src])) return;
        // A worker with a different system prompt cannot replace the shared
        // checkpoint while another lane can still supply its KV pages.
        for(uint32_t l=0;l<lanes;++l)
            if(!approximate[l] && shares_common(resident[l]))return;
        for (auto& s : r) {
            const size_t stride = slot_bytes(s);
            sys.copy(s.cache_slot + lanes * stride, s.cache_slot + src * stride, stride);
#ifdef M5N_PACKED
            if (use_mtp) sys.copy(s.mtp_cache + lanes * live_bytes, s.mtp_cache + src * live_bytes, live_bytes);
#endif
        }
        common = resident[src];
    }
    // The source may be busy decoding. Its checked prompt prefix is immutable
    // and its saved GDP/MTP checkpoint is separate from the live rings.
    bool clone_prefix(const std::vector<int>& ids) {
        uint32_t src = lane, n = 0;
        for (uint32_t l = 0; l < lanes; ++l) {
            if (l == lane || approximate[l] || resident[l].tokens.size() <= n) continue;
            const auto match = resident[l].match(ids);
            if (match) src = l, n = match;
        }
        bool ancestor = false;
        if (!n && common.match(ids)) {
            for (uint32_t l = 0; l < lanes; ++l) {
                if (l == lane || approximate[l] || !shares_common(resident[l])) continue;
                src = l;
                n = uint32_t(common.tokens.size());
                ancestor = true;
                break;
            }
        }
        if (!n) return false;
        if (!ancestor && share_prefix) anchor(src);
        const auto delta = int64_t(src) - int64_t(lane);
        for (auto& s : r) {
            const auto block = [&](Block& b) {
                if(n<=shared_rows) return;
                auto* kv=b.kv+shared_rows*mk::kKvRow;
                auto* ik=b.ikey+shared_rows*mk::kIkeyRow;
                sys.copy(kv, kv + delta * ctx_rows * mk::kKvRow, size_t(n-shared_rows) * mk::kKvRow);
                sys.copy(ik, ik + delta * ctx_rows * mk::kIkeyRow, size_t(n-shared_rows) * mk::kIkeyRow);
            };
            for (auto& b : s.blocks) if (b.mixer != 'G') block(b);
#ifdef M5N_PACKED

#else
            if (use_mtp) block(s.mtp);
#endif
            const size_t stride = slot_bytes(s);
            sys.copy(s.cache_slot + lane * stride, s.cache_slot + (ancestor ? lanes : src) * stride, stride);
#ifdef M5N_PACKED
            if (use_mtp)
                sys.copy(s.mtp_cache + lane * live_bytes, s.mtp_cache + (ancestor ? lanes : src) * live_bytes,
                         live_bytes);
#endif
        }
        resident[lane] = ancestor ? common : resident[src];
        std::fprintf(stderr, "cloned %u prefix tokens from lane %u to %u\n", n, src, lane);
        return true;
    }
    std::deque<Resting> resting;
    std::array<uint64_t, vm::kLaneMaxLanes> last_use{};
    uint64_t use_clock = 0;
    uint64_t affinity(uint32_t l, const std::vector<int>& ids) const {
        const auto n = resident[l].match(ids);
        if (n) return (1ull << 63) + n;
        if (resident[l].tokens.empty()) return 1ull << 62;
        // Among occupied slots, prefer an expired or short prefix to a
        // recent long session. Under saturation ordinary LRU breaks ties.
        const bool recent = resting_ttl_sec && resident[l].tokens.size() >= boundary &&
                            RestClock::now() < protect_until[l];
        return (recent ? 0 : (1ull << 61)) + (use_clock - last_use[l]);
    }
    template<class Copy>
    void visit_resting(uint32_t n, Copy fn) {
        auto copy = [&](void* ptr,size_t bytes,size_t row=0) {
            if constexpr (requires { fn(ptr,bytes,row); }) fn(ptr,bytes,row);
            else fn(ptr,bytes);
        };
        for (auto& s : r) {
            const auto block = [&](Block& b) {
                copy(b.kv, size_t(n) * mk::kKvRow, mk::kKvRow);
                copy(b.ikey, size_t(n) * mk::kIkeyRow, mk::kIkeyRow);
            };
            for (auto& b : s.blocks) if (b.mixer != 'G') block(b);
#ifdef M5N_PACKED
            if (use_mtp) {
                if (full_fixture)
                    block(s.mtp);
                else
                    copy(s.mtp_cache + lane * live_bytes, live_bytes, mk::kKvRow);
            }
#else
            if (use_mtp) block(s.mtp);
#endif
            copy(s.cache_slot + slot_bytes(s) * lane, slot_bytes(s));
        }
    }
    auto layout(uint32_t n = boundary) {
        std::vector<std::pair<size_t,size_t>> result;
        visit_resting(n,[&](void*,size_t bytes,size_t row){ result.emplace_back(bytes,row); });
        return result;
    }
    void configure_sessions() {
#ifndef M5N_COW
        if(session_disk.attempted || !std::getenv("M5N_SESSION_DIR") ||
           !snapshot.path.empty() || resting_int8 || std::getenv("M5N_MEASURE")) return;
        // The production engine supplies the GGUF and effective decode flags.
        const auto identity = [&]<class E>(E& engine) -> std::string {
            if constexpr (requires { engine.L.g.path(); engine.topk; engine.nblocks; engine.replay; }) {
                const auto model=vm::session_model_key(engine.L.g.path());
                const auto build=vm::session_build_key();
                if(model.empty() || build.empty()) return {};
                std::ostringstream key;
#ifdef M5N_PACKED
                key << "Nano-ring-session-v2/" << model << '/' << build << '/' << lanes << '/' << ctx_rows << '/'
#else
                key << "Nano-session-v1/" << model << '/' << build << '/' << lanes << '/' << ctx_rows << '/'
#endif
                    << engine.topk << '/' << engine.nblocks << '/' << engine.replay << '/' << use_mtp;
                for(auto [bytes,row]:layout()) key<<'/'<<bytes<<':'<<row;
                return key.str();
            }
            return {};
        };
        try {
            if(session_disk.open(std::getenv("M5N_SESSION_DIR"),identity(*this),ctx_rows)) {
                std::fprintf(stderr,"Nano exact disk spill enabled, 10 independent slots\n");
                return;
            }
        } catch(const std::exception&) { session_disk.attempted=true; }
        std::fprintf(stderr,"Nano disk cache unavailable, using existing cache policy\n");
#endif
    }
    bool session_room(uint32_t n) {
        size_t bytes=0, largest=0;
        for(auto [size,row]:layout(n)) {
            bytes+=size;
            largest=std::max(largest,size);
        }
        // SavedPages stages one complete plane while copying its pages.
        return vm::session_ram_room(bytes+largest);
    }
    Resting capture(const vm::ResidentPrefix& current, bool park = false) {
        Resting saved;
        const auto& base = snapshot.root.prefix.tokens;
        saved.exact_rows = uint32_t(current.tokens.size());
        if (approximate[lane]) saved.exact_rows = std::min(saved.exact_rows, exact_rows[lane]);
        const auto* parent = !base.empty() && saved.exact_rows>=base.size() &&
            std::equal(base.begin(),base.end(),current.tokens.begin()) ? &snapshot.root : nullptr;
        visit_resting(uint32_t(current.tokens.size()), [&](void* ptr,size_t bytes,size_t row) {
            // Per-rank slot = FP32 GDP state + conv history + final hidden row.
            const size_t hidden = vm::kDim * sizeof(float);
            if (!row && bytes < hidden) throw std::runtime_error("short GDP slot");
            const size_t quant = park && resting_int8 && !row ? bytes - hidden : 0;
#ifdef M5N_PACKED
            // The ring uses physical positions modulo ring. Its pages do not
            // describe a monotonically growing prefix. Copy this plane in full.
            bool draft = false;
            if (use_mtp && row && bytes == live_bytes)
                for (auto& s : r)
                    draft |= ptr == s.mtp_cache + size_t(lane) * live_bytes;
            saved.append(
                ptr, bytes, row, draft ? nullptr : parent,
                [&](void* d, void* src, size_t n) { sys.from_device(d, src, n); }, quant);
#else
            saved.append(ptr,bytes,row,parent,[&](void* d,void* src,size_t n){sys.from_device(d,src,n);},quant);
#endif
        });
        saved.prefix = current;
        if (parent) std::fprintf(stderr,"shared %zu host bytes for displaced prefix\n",saved.shared_bytes);
        return saved;
    }
    void publish() {
        touch_resting(lane);
        if (approximate[lane] || !snapshot.create || resident[lane].tokens.size()!=boundary || !snapshot.root.planes.empty()) return;
        flush();
        snapshot.root=capture(resident[lane]);
        const bool ok=snapshot.image(snapshot.root,true,layout());
        std::fprintf(stderr,"prefix snapshot %s %s\n",ok?"saved":"write failed",snapshot.path.c_str());
    }
    void exchange_resting(const std::vector<int>& ids) {
        auto& current = resident[lane];
        last_use[lane] = ++use_clock;
        configure_sessions();
        const bool spill=session_disk.enabled();
        if (!retain && !spill) return;
        if (current.match(ids)) {
            if (share_prefix && !shares_common(current)) {
                flush();
                anchor(lane);
            }
            return;
        }
        const bool local_ancestor = share_prefix && !approximate[lane] && common.match(ids) && shares_common(current);
        Resting hit;
        auto found=resting.end();
        uint32_t best=0;
        for(auto it=resting.begin();it!=resting.end();++it) {
            const auto n=it->prefix.match(ids);
            if(n>best) best=n, found=it;
        }
        if(found!=resting.end()) {
            hit=std::move(*found);
            resting.erase(found);
        }
        flush();
        // Touch a matching disk slot before selecting a spill victim. This
        // protects a returning LRU conversation even with all ten slots full.
        if (spill && hit.prefix.tokens.empty()) {
            if (session_disk.load(ids,hit,[&](uint32_t n) {
                auto geometry=layout(n);
                if(!session_room(n)) geometry.clear();
                return geometry;
            })) std::fprintf(stderr,"Nano disk hit %zu tokens on lane %u\n",hit.prefix.tokens.size(),lane);
        }
        // An immutable root is already parked exactly. Never duplicate it,
        // displace another branch for it, or round it through INT8.
        // A short fork can be re-read much faster than moving a multi-GB
        // checkpoint. Only skip parking if its exact ancestor survives.
        bool rebuild_tail=false;
#ifdef M5N_PACKED
        if(share_prefix && common.tokens.size()>=65536 && shares_common(current) &&
           current.tokens.size()-common.tokens.size()<=512){
            rebuild_tail=local_ancestor;
            for(uint32_t l=0;l<lanes && !rebuild_tail;++l)
                rebuild_tail=l!=lane && !approximate[l] && shares_common(resident[l]);
        }
#endif
        if (!rebuild_tail && current.tokens.size()>shared_rows && current.tokens != snapshot.root.prefix.tokens) {
            const auto n=uint32_t(current.tokens.size());
            if (!spill || session_room(n)) {
                if (resting.size() >= 2) resting.pop_front();
                resting.push_back(capture(current, true));
                if (spill && !approximate[lane] && n>=8192)
                    session_disk.spill(resting.back(),layout(n));
            }
        }
        current.tokens.clear();
        approximate[lane] = false;
        if (hit.prefix.tokens.empty()) {
            if (local_ancestor) {
                for (auto& s : r) {
                    const size_t stride = slot_bytes(s);
                    sys.copy(s.cache_slot + lane * stride, s.cache_slot + lanes * stride, stride);
#ifdef M5N_PACKED
                    if (use_mtp)
                        sys.copy(s.mtp_cache + lane * live_bytes, s.mtp_cache + lanes * live_bytes, live_bytes);
#endif
                }
                current = common;
                std::fprintf(stderr, "reused shared checkpoint for %zu tokens on lane %u\n", current.tokens.size(), lane);
                return;
            }
            if (share_prefix && clone_prefix(ids)) return;
            if (ids.size()<=boundary) return;
            if (snapshot.root.planes.empty()) {
                if (snapshot.path.empty()) return;
                Resting candidate;
                candidate.prefix.save(ids,boundary);
                if (!snapshot.image(candidate,false,layout())) return;
                snapshot.root=std::move(candidate);
                std::fprintf(stderr,"prefix snapshot loaded %s\n",snapshot.path.c_str());
            }
            if (!snapshot.root.prefix.match(ids)) return;
            hit=snapshot.root;
        }
        size_t index = 0;
        visit_resting(uint32_t(hit.prefix.tokens.size()), [&](void* ptr, size_t bytes,size_t row) {
            size_t skip = 0;
#ifdef M5N_COW
            if (archive_loaded) skip = shared_rows * row;
#else
            (void)row;
#endif
            hit.restore(index++,ptr,bytes,[&](void* d,void* src,size_t n){
#ifdef M5N_COW
                if(row && !archive_loaded) {
                    const size_t head=shared_rows*row;
                    if(n<head) die("short shared plane");
                    sys.to_device(d,src,head);
                    sys.to_device(static_cast<uint8_t*>(d)+head,static_cast<uint8_t*>(src)+head,n-head);
                    return;
                }
#endif
                sys.to_device(d,src,n);
            },skip);
        });
#ifdef M5N_COW
        archive_loaded=true;
#endif
        approximate[lane] = hit.compressed();
        exact_rows[lane] = hit.exact_rows;
        if (approximate[lane]) std::fprintf(stderr,"restored INT8 GDP checkpoint to FP32 on lane %u\n",lane);
        current = std::move(hit.prefix);
        std::fprintf(stderr, "restored %zu tokens from host on lane %u\n", current.tokens.size(), lane);
    }
