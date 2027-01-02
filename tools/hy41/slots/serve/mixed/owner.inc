    // Enter only after Prompt::read has fenced the complete reader tile.
    // The ticket for its eventual destination remains leased even when the
    // reader's physical KV occupies row zero, separate from that destination.
    static constexpr uint32_t mixed_rows=HY41_MIXED_ROWS;
    static constexpr uint32_t mixed_passes=HY41_MIXED_PASSES;
    static_assert(mixed_rows==128 || mixed_rows==256 || mixed_rows==512);
    static_assert(mixed_passes==1 || mixed_passes==8 || mixed_passes==32);
#ifdef HY41_SLOT_CPU_FIXTURE
    uint32_t reader_target() const { return reader_ ? reader_->target : no_slot; }
#endif

    bool has_decoder(const Lease& reader) {
        check(reader,Task::prefill);
        if (reader_ || !reader.count || reader.target!=reader.rows[0].slot ||
            request(reader.target).made() || (reader.target && occupied(0)))
            fault("unsafe reader suspension");
        bool active=false;
        for (uint32_t s=1;s<capacity_;++s) if (s!=reader.target && occupied(s)) {
            if (request(s).cancelled) done(s,Notice::cancelled);
            else active=true;
        }
        return active && !request(reader.target).cancelled;
    }
    bool suspend_here(const Lease& reader,uint32_t frontier) {
        check(reader,Task::prefill);
        const auto n=request(reader.target).first;
        if (!frontier || frontier>n || (frontier<n && frontier%128u))
            fault("unexpected prefill frontier");
        // Finish a short prompt in one reader. In a long prompt avoid the
        // weight conversions once the last older request completes.
        return has_decoder(reader) && n>65536u && frontier<n && frontier%mixed_rows==0;
    }
    Lease between(const Lease& reader,uint32_t frontier) {
        if (!suspend_here(reader,frontier)) fault("no decoder at this cut");
        if (frontier<last_cut_) fault("nonmonotonic reader displacement");
        if (frontier!=last_cut_) { last_cut_=frontier; at_cut_=0; }
        if (++at_cut_>mixed_passes) fault("decode burst over budget");
        reader_=reader;
        begin(Task::decode);
        for (uint32_t s=1;s<capacity_;++s)
            if (s!=reader.target && occupied(s))
                lease_.rows[lease_.count++]=ticket(s);
        if (!lease_.count) fault("empty mixed pass");
        return lease_;
    }
