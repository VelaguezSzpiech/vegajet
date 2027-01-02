// SPDX-License-Identifier: AGPL-3.0-only
// The single native serve loop owns the store. A miss always rebuilds from
// zero. Only a fully fenced reader cut is published, never generated rows.
#pragma once
#include "core/hy41_serve.hpp"
#include "core/hy41_sessions.hpp"
#include <charconv>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace vegajet::hy41 {
class GBridge {
    using Request = Serve::Request;
    using Clock = std::chrono::steady_clock;
    Sessions::Config cfg_{};
    std::unique_ptr<Sessions> cache_;
    static long long elapsed(Clock::time_point start) {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    }
    static bool number(const std::string& s,uint32_t& v) {
        const auto end = s.data()+s.size();
        auto r = std::from_chars(s.data(),end,v);
        return r.ec == std::errc{} && r.ptr == end && v;
    }
public:
    bool enabled() const { return cfg_.ram != 0; }
    bool configure(const std::string& slots,const std::string& mib,const std::string& identity) {
        uint32_t n=0,m=0;
        if (enabled() || !number(slots,n) || !number(mib,m) || n>32 || m>32768 ||
            identity.size()!=64 || identity.find_first_not_of("0123456789abcdef")!=std::string::npos)
            return false;
        cfg_.ram=uint64_t(m)<<20;
        cfg_.slots=n;
        cfg_.identity=identity;
        return true;
    }
    void open(uint32_t context,uint32_t format) {
        if (!enabled() || cache_ || context%128 || context<=kTopPositions || context>kMaxContext ||
            format!=(context<=262144 ? far::kFar8 : far::kFar5))
            throw std::invalid_argument("invalid G context or KV identity");
        cfg_.format=format;
        cfg_.context=context;
        cache_=std::make_unique<Sessions>(cfg_);
        std::printf("GSESSION READY slots=%u mib=%llu context=%u\n",cfg_.slots,
                    static_cast<unsigned long long>(cfg_.ram>>20),context);
    }

    bool capture_at(const Request& req,uint32_t n) const {
        return req.multi && n<req.tokens.size() && n>=512 && n%128==0 &&
               (n==Sessions::boundary(req.shared) || n==Sessions::boundary(req.anchor) ||
                n==Sessions::boundary(req.tokens.size()-1));
    }

    bool capture(const Request& req,uint32_t n,const Sessions::Read& read,const Sessions::Stop& stop) {
        if (!cache_ || !capture_at(req,n)) return false;
        const bool shared=n==Sessions::boundary(req.shared);
        const auto& scope=shared ? req.group : req.session;
        if (scope.empty()) throw std::invalid_argument("G missing capability");
        const auto start=Clock::now();
        uint64_t bytes=0;
        const bool kept=cache_->save(Sessions::Ids(req.tokens).first(n),scope,
            [&](uint32_t card,Sessions::Span s,unsigned char* dst) {
                if (!read(card,s,dst)) return false;
                bytes+=s.bytes;
                return true;
            },stop);
        std::printf("GSESSION SAVE case=ask-%s cut=%u kind=%s kept=%d bytes=%llu us=%lld entries=%zu resident=%llu\n",
            req.id.c_str(),n,shared ? "group" : "private",int(kept),
            static_cast<unsigned long long>(bytes),elapsed(start),cache_->count(),
            static_cast<unsigned long long>(cache_->resident()));
        return kept;
    }

    Sessions::Hit restore(const Request& req,const Sessions::Write& write,const Sessions::Stop& stop) {
        if (!cache_ || !req.multi || !req.fresh || req.ram || req.session.empty() ||
            req.shared>=req.tokens.size() || (req.group.empty() && req.shared))
            throw std::invalid_argument("invalid G request");
        const auto start=Clock::now();
        uint64_t bytes=0;
        const auto hit=cache_->restore(req.tokens,req.session,req.group,req.shared,
            [&](uint32_t card,Sessions::Span s,Sessions::Bytes data) {
                if (!write(card,s,data)) return false;
                bytes+=data.size();
                return true;
            },stop);
        if (hit.rows && (!bytes || hit.rows>=req.tokens.size() || hit.rows%128 ||
                         hit.rows<512 || req.tokens.size()<512))
            throw std::runtime_error("invalid G checkpoint");
        if (!hit.rows && bytes && !stop())
            throw std::runtime_error("partial G upload");
        std::printf("GSESSION LOAD case=ask-%s cut=%u source=%s bytes=%llu us=%lld\n",
            req.id.c_str(),hit.rows,hit.source,static_cast<unsigned long long>(bytes),elapsed(start));
        return hit;
    }
};
}  // namespace vegajet::hy41
