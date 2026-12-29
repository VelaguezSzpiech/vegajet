    // Prompt cache, part of Engine: runs the plans of tools/m5n/m5n_prompt_cache.hpp in card memory.
    // A page holds the attention rows of 32 tokens, for every sparse block and the draft block. A checkpoint holds, for every
    // GDP block, the state slot and the last four convolution rows, and the hidden row before the next token.
    // Checkpoints exist at multiples of 32 only: the state is ring slot 0 there and the last four rows are slots 4..7.
    static_assert(vm::kCacheChunk == kMaxChunk && vm::kCacheChunk % 8 == 0);
    vm::PromptCache pcache;
    uint32_t cache_pages = 0, cache_slots = 0;  // 0: no cache
    bool cache_use = false;                     // for the next prompt
    uint32_t cached = 0;                        // tokens the last prompt did not have to run
    std::function<bool()> stop_prompt;          // asked between two chunks; true ends the prompt early (its result is -1)

    static constexpr size_t kKvPage = size_t(vm::kCacheChunk) * mk::kKvRow, kIkeyPage = size_t(vm::kCacheChunk) * mk::kIkeyRow;
    static size_t gdp_state(uint32_t nh) { return size_t(nh) * 64 * 128 * sizeof(float); }
    static size_t gdp_conv(uint32_t nh) { return size_t(4) * nh * 704 * sizeof(float); }
    static size_t page_bytes(const Rank& s, bool mtp) {
        size_t n = mtp ? 1 : 0;
        for (const Block& b : s.blocks) n += b.mixer != 'G';
        return n * (kKvPage + kIkeyPage);
    }
    static size_t slot_bytes(const Rank& s) {
        size_t n = D * sizeof(float);
        for (const Block& b : s.blocks)
            if (b.mixer == 'G') n += gdp_state(b.gdp.nh) + gdp_conv(b.gdp.nh);
        return n;
    }
    // Up to `mb` MB on every card, but at least 1 GB stays free there. Several ranks on one card share it.
    void open_cache(uint32_t mb, const std::vector<int>& devs, bool mtp) {
        uint32_t pages = ~0u, slots = ~0u;
        for (uint32_t k = 0; k < R; ++k) {
            uint64_t avail = 0;
            vjhsa::check(hsa_agent_get_info(sys.gpus[size_t(devs[k])], hsa_agent_info_t(HSA_AMD_AGENT_INFO_MEMORY_AVAIL), &avail), "free memory");
            const uint64_t ranks = uint64_t(std::count(devs.begin(), devs.end(), devs[k]));
            const uint64_t room = std::min<uint64_t>(uint64_t(mb) << 20, avail > (1ull << 30) ? (avail - (1ull << 30)) / ranks : 0);
            const size_t page = page_bytes(r[k], mtp);
            pages = std::min<uint64_t>(pages, page ? room * 3 / 10 / page : 65536);
            slots = std::min<uint64_t>(slots, room * 7 / 10 / slot_bytes(r[k]));
        }
        pages = std::min(pages, 65536u);
        if (pages < 32 || slots < 4) {
            std::fprintf(stderr, "vj_m5n_engine: no room for a prompt cache\n");
            return;
        }
        for (auto& s : r) {
            s.cache_page = static_cast<uint8_t*>(s.q.alloc(page_bytes(s, mtp) * pages));
            s.cache_slot = static_cast<uint8_t*>(s.q.alloc(slot_bytes(s) * slots));
            s.cache_prev = f(s, D);
            s.cache_table = static_cast<uint32_t*>(sys.host_alloc(size_t(kCtxCap / vm::kCacheChunk) * 8));
        }
        pcache = vm::PromptCache(pages, slots);
        cache_pages = pages, cache_slots = slots;
        std::fprintf(stderr, "vj_m5n_engine: prompt cache: %u pages of 32 tokens, %u checkpoints (%.1f MB each) per card\n", pages, slots, double(slot_bytes(r[0])) / 1e6);
    }
    // Recorded only. The first launch waits for everything before it, the others run side by side.
    void record_pages(const std::vector<vm::PromptCache::Copy>& list, bool save) {
        if (list.empty()) return;
        for (auto& s : r) {
            for (size_t i = 0; i < list.size(); ++i) s.cache_table[2 * i] = list[i].chunk, s.cache_table[2 * i + 1] = list[i].page;
            uint8_t* pool = s.cache_page;
            bool first = true;
            const auto go = [&](uint8_t* chat, size_t bytes) {
                s.q.dispatch(s.k.page_copy, vm::PageCopyKA{uint64_t(chat), uint64_t(pool), uint64_t(s.cache_table), uint32_t(bytes), save}, first, uint32_t(list.size()));
                pool += bytes * cache_pages;
                first = false;
            };
            for (Block& b : s.blocks)
                if (b.mixer != 'G') go(b.kv, kKvPage), go(b.ikey, kIkeyPage);
            if (use_mtp) go(s.mtp.kv, kKvPage), go(s.mtp.ikey, kIkeyPage);
        }
    }
    void record_state(uint32_t slot, bool save) {
        for (auto& s : r) {
            uint8_t* at = s.cache_slot + size_t(slot) * slot_bytes(s);
            bool first = true;
            const auto go = [&](uint64_t live, size_t bytes) {
                const uint64_t kept = uint64_t(at);
                s.q.dispatch(s.k.state_copy, vm::StateCopyKA{save ? kept : live, save ? live : kept, uint32_t(bytes), 0}, first,
                             uint32_t((bytes + vm::kCacheCopyGroup - 1) / vm::kCacheCopyGroup));
                at += bytes;
                first = false;
            };
            for (Block& b : s.blocks)
                if (b.mixer == 'G') go(b.gdp.s_ring, gdp_state(b.gdp.nh)), go(b.gdp.conv_ring + gdp_conv(b.gdp.nh), gdp_conv(b.gdp.nh));
#ifdef M5N_PACKED
            if (use_mtp) {
                go(uint64_t(save ? s.prev : s.cache_prev), D * sizeof(float));
                auto* stored = s.mtp_cache + size_t(slot) * live_bytes;
                // Never persist stale draft rows from an unrelated shorter prompt.
                const uint32_t n = save ? std::min(pos, ring) * mk::kKvRow : live_bytes;
                draft_copy(s, save ? stored : s.mtp.kv, save ? s.mtp.kv : stored, n, false);
                if (n < live_bytes) draft_copy(s, stored + n, s.zeros, live_bytes - n, false);
            }
#else
            if (use_mtp) go(uint64_t(save ? s.prev : s.cache_prev), D * sizeof(float));
#endif
        }
    }

    // Everything the next step reads after a prompt of n tokens, as bytes (for --cache-check).
    std::vector<uint8_t> prompt_state(uint32_t n) {
        flush();
        std::vector<uint8_t> out;
        const auto add = [&](const void* p, size_t bytes) {
            out.resize(out.size() + bytes);
            sys.from_device(out.data() + out.size() - bytes, p, bytes);
        };
        for (auto& s : r) {
            for (Block& b : s.blocks) {
                if (b.mixer != 'G') {
                    add(b.kv, size_t(n) * mk::kKvRow), add(b.ikey, size_t(n) * mk::kIkeyRow);
                    continue;
                }
                const size_t row = size_t(b.gdp.nh) * 704 * sizeof(float);
                add(reinterpret_cast<const uint8_t*>(b.gdp.s_ring) + (n & 7u) * gdp_state(b.gdp.nh), gdp_state(b.gdp.nh));
                for (uint32_t d = 1; d <= 3 && d <= n; ++d) add(reinterpret_cast<const uint8_t*>(b.gdp.conv_ring) + ((n - d) & 7u) * row, row);
            }
#ifdef M5N_PACKED
            if (use_mtp) add(s.mtp.kv, std::min(n, ring) * mk::kKvRow), add(s.prev, D * sizeof(float));
#else
            if (use_mtp) add(s.mtp.kv, size_t(n) * mk::kKvRow), add(s.mtp.ikey, size_t(n) * mk::kIkeyRow), add(s.prev, D * sizeof(float));
#endif
        }
        return out;
    }
