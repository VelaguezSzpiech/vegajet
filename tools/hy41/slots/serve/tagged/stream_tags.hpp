// SPDX-License-Identifier: AGPL-3.0-only
// This tag is sent with the atomic newline, after the potentially very long
// token vector. A response can only use a tag read from a complete request.
#pragma once
#include "tools/hy41/slots/stream.hpp"
#include <map>
#include <string>

namespace vegajet::hy41::slots {
class StreamTags {
    struct Tags { std::string gen, stop; };
    std::map<uint64_t,Tags> pending_;
    bool used(std::string_view tag) const {
        return std::ranges::any_of(pending_,[&](const auto& entry) {
            return entry.second.gen==tag || entry.second.stop==tag;
        });
    }
    static void need(bool ok,const char* why) {
        if (!ok) throw std::invalid_argument(why);
    }
public:
    // Rejected or cancelled requests may await their END until the current
    // service poll completes. The poll counts every line including STOP.
    static constexpr unsigned poll_limit=32;
    static constexpr unsigned max_tags=4+SlotOwner::max_pending+poll_limit;
    static constexpr size_t tag_chars=32;
    static bool valid(std::string_view tag) {
        return tag.size()==tag_chars && std::ranges::all_of(tag,[](char c) {
            return ('0'<=c && c<='9') || ('a'<=c && c<='f');
        });
    }
    static std::string_view peel(std::string_view& line) {
        need(line.size()>tag_chars+1 && line[line.size()-tag_chars-1]==' ',"missing private command tag");
        const auto token=line.substr(line.size()-tag_chars);
        need(valid(token),"invalid private command tag");
        line.remove_suffix(tag_chars+1);
        return token;
    }
    void admit(uint64_t id,std::string_view tag) {
        need(valid(tag) && pending_.size()<max_tags && !used(tag),"duplicate or excessive private tag");
        need(pending_.emplace(id,Tags{std::string(tag),{}}).second,"duplicate private tag owner");
    }
    void cancel(uint64_t id,std::string_view tag) {
        auto it=pending_.find(id);
        need(it!=pending_.end() && valid(tag),"orphan private STOP");
        if (!it->second.stop.empty()) return; // the first observed STOP owns the acknowledgement
        need(!used(tag),"reused private STOP tag");
        it->second.stop=tag;
    }
    std::string suffix(uint64_t id,bool cancelled) const {
        const auto it=pending_.find(id);
        need(it!=pending_.end(),"private response has no request");
        const auto& t=it->second;
        if (cancelled) {
            need(!t.stop.empty(),"cancelled private response has no STOP");
            return " "+t.gen+" "+t.stop;
        }
        return " "+t.gen;
    }
    void retire(uint64_t id) {
        need(pending_.erase(id)==1,"unknown private tag owner on completion");
    }
    bool idle() const { return pending_.empty(); }
};
}  // namespace vegajet::hy41::slots
