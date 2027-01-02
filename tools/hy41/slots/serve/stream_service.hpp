// SPDX-License-Identifier: AGPL-3.0-only
// One owner, one pipe reader. All events are recorded on that thread, and
// only TP3 completion fences supply token times. A queued job owns no slot.
#pragma once
#include "tools/hy41/slots/stream_wire.hpp"
#include "tools/hy41_determinism.hpp"
#include <csignal>
#include <ctime>
#include <map>

namespace vegajet::hy41::slots {
inline uint64_t stream_now() {
    timespec t{};
    if (clock_gettime(CLOCK_MONOTONIC,&t) || t.tv_sec<0 || t.tv_nsec<0 || t.tv_nsec>=1000000000)
        throw std::runtime_error("invalid monotonic clock");
    return uint64_t(t.tv_sec)*1000000000u + t.tv_nsec;
}

class StreamService {
    struct Track {
        std::string name;
        std::optional<diagnostic::Trace> trace;
        uint64_t load=0, first=0, last=0;
        uint32_t frontier=0;
        bool reader=false, started=false;
    };
    SlotOwner& owner_;
    StreamWire& pipe_;
    bool open_=true;
    std::map<uint64_t,Track> tracks_;
    static std::string dec(uint64_t a) { return std::to_string(a); }
    static std::string ms(uint64_t ns) {
        return dec(ns/1000000u)+"."+dec(1000000u + ns%1000000u).substr(1);
    }
    static void need(bool ok,const char* why) {
        if (!ok) throw std::logic_error(why);
    }
    static void log(const std::string& line) {
        if (std::printf("HY41SLOT %s\n",line.c_str())<0 || std::fflush(stdout) || std::ferror(stdout))
            throw std::runtime_error("private lifecycle log failed");
    }
    static void life(const char *verb,RowTicket t,uint32_t count,uint64_t stamp,const std::string& extra={}) {
        log(std::string(verb)+" id="+dec(t.id)+" gen="+dec(t.generation)+" slot="+dec(t.slot)+
            " count="+dec(count)+" ns="+dec(stamp)+extra);
    }
    void say(const std::string& line) {
        // Closing the request FD also terminates the client. Never let a
        // missing response reader strand the owner while draining leases.
        if (open_) pipe_.send(line);
    }
    void terminal(const Completion& event,const std::string& reason) {
        const auto id=event.ticket.id;
        const auto count=event.total;
        const auto rounds=count ? count-1u : 0u;
        uint64_t first=0,last=0;
        auto found=tracks_.find(id);
        if (reason=="rejected") need(found==tracks_.end(),"rejection of admitted session");
        else {
            need(found!=tracks_.end(),"orphan private terminal");
            auto& a=found->second;
            if (a.trace) {
                auto& trace=*a.trace;
                if (!count) {
                    need(reason=="cancelled","empty completed session");
                    const auto at=a.reader ? trace.prompt-1u : a.frontier;
                    need(at<trace.prompt,"incomplete prefill cancellation");
                    if (std::printf("HY41V2 PREFILL_CANCEL case=%s phase=%s at=%u\n",
                            trace.name,a.reader ? "recompute" : "reader",at)<0)
                        throw std::runtime_error("private cancellation evidence");
                }
                need(trace.end(count,reason.c_str(),0,0),"private terminal trace");
            } else need(!count && !a.frontier && !a.started && reason=="cancelled",
                        "missing native trace");
            first=a.first;
            last=a.last;
            need(bool(first)==bool(count) && (rounds ? last>first : last==first),"token fence order");
            tracks_.erase(found);
        }
        life("END",event.ticket,count,stream_now()," reason="+reason+" rounds="+dec(rounds)+
             " first_ns="+dec(first)+" last_ns="+dec(last));
        say("END "+dec(id)+" "+reason+" "+dec(rounds)+" 0 0 "+ms(last-first));
    }
public:
    StreamService(SlotOwner& owner,StreamWire& pipe):owner_(owner),pipe_(pipe) {}
    void ready() {
        log("READY capacity="+dec(owner_.capacity())+" context=262144 ns="+dec(stream_now()));
        say("READY 262144 "+dec(owner_.capacity()));
    }
    bool open() const { return open_; }
    void pump(int wait_ms=0) {
        if (open_ && !pipe_.poll_commands(owner_,wait_ms)) {
            open_=false;
            owner_.cancel_all();
        }
        events();
    }
    void finish() const {
        need(!open_ && tracks_.empty() && !owner_.pending(),"missing private terminal");
        for (uint32_t m=0;m<owner_.capacity();++m) need(!owner_.occupied(m),"active private lease");
        log("DRAIN ns="+dec(stream_now()));
    }
    void load(const Lease& action) {
        const auto t=action.rows[0];
        auto& a=tracks_.at(t.id);
        const auto& q=owner_.request(t.slot);
        need(!a.load && !q.made() && action.task==Task::prefill && t==owner_.ticket(t.slot),
             "invalid private reader");
        a.load=stream_now();
        life("LOAD",t,0,a.load," epoch="+dec(action.epoch)+" prompt="+dec(q.first)+" budget="+dec(q.budget));
    }
    void begin(RowTicket t) {
        auto& a=tracks_.at(t.id);
        const auto& q=owner_.request(t.slot);
        need(a.load && !a.trace && !q.cancelled && t==owner_.ticket(t.slot),"invalid reader admission");
        a.name="ask-"+dec(t.id);
        auto& z=a.trace.emplace(a.name.c_str(),q.tokens,true);
        need(z.active && z.details,"private trace must include raw ranks and tiles");
        z.begin(q.tokens,SlotOwner::context,q.budget,8,false,0,"miss","off");
    }
    void progress(RowTicket t,uint32_t done) {
        auto& a=tracks_.at(t.id);
        const uint32_t n=a.trace.value().prompt;
        need(!a.reader && a.frontier<n && done==std::min(n,a.frontier+128u),"private reader frontier");
        a.frontier=done;
        const uint64_t now=stream_now();
        life("READ",t,0,now," done="+dec(done)+" total="+dec(n));
        say("READ "+dec(t.id)+" "+dec(done)+" "+dec(n)+" "+ms(now-a.load));
    }
    diagnostic::Trace& read_rank(RowTicket t,uint32_t id,const float* v,const uint32_t* ids) {
        auto& a=tracks_.at(t.id);
        auto& z=a.trace.value();
        need(!a.reader && a.frontier==z.prompt && z.row(false,z.prompt,id,v,ids),"invalid private reader rank");
        a.reader=true;
        return z;
    }
    void step(const Lease& action,uint64_t before,uint64_t after) const {
        need(action.task==Task::decode && before && after>before && action.count==owner_.width(),
             "invalid private pass clock");
        std::string desc;
        for (uint32_t r=0;r<action.count;++r) {
            const auto t=action.rows[r];
            need(t==owner_.ticket(owner_.slot(r)) && tracks_.at(t.id).started,"private row was not started");
            if (r) desc+=',';
            desc+=dec(t.id)+":"+dec(t.generation)+":"+dec(t.slot)+":"+dec(owner_.pos(r));
        }
        log("STEP epoch="+dec(action.epoch)+" count="+dec(action.count)+" begin_ns="+dec(before)+
            " end_ns="+dec(after)+" rows="+desc);
    }
    template<class Row,class TraceState>
    void events(const Lease& action,const Row* rows,uint64_t after,TraceState state) {
        for (const auto& event:owner_.drain()) {
            const auto t=event.ticket;
            const auto key=dec(t.id);
            const auto count=event.total;
            switch (event.kind) {
            case Notice::accept:
                need(tracks_.try_emplace(t.id).second,"duplicate private admission");
                life("ACCEPT",t,0,stream_now());
                break;
            case Notice::start: {
                auto& a=tracks_.at(t.id);
                need(a.reader && !a.started && t==owner_.ticket(t.slot),"invalid private start");
                a.started=true;
                const uint64_t stamp=stream_now();
                const auto elapsed=dec((stamp-a.load)/1000000u);
                life("START",t,0,stamp," prompt_ms="+elapsed);
                say("START "+key+" 0 "+elapsed+" miss");
                break;
            }
            case Notice::move:
                need(action.task==Task::transfer && action.rows[0].slot==0 && t.id==action.rows[0].id &&
                     t.slot==action.target && tracks_.at(t.id).started,"invalid private relocation");
                life("MOVE",t,count,stream_now()," epoch="+dec(action.epoch)+" from_gen="+dec(action.rows[0].generation));
                break;
            case Notice::token: {
                auto& a=tracks_.at(t.id);
                auto& z=a.trace.value();
                need(rows && a.started && event.row<action.count && t==action.rows[event.row] &&
                     count==z.emitted+1 && after>a.last,"invalid private commit");
                const auto& q=rows[event.row];
                const uint32_t at=z.prompt+count-1;
                need(event.token==q.best && z.row(true,at,q.best,q.v,q.id),"private committed rank");
                if (!a.first) {
                    a.first=after;
                    state(z,event.row);
                }
                a.last=after;
                life("TOK",t,count,stream_now()," epoch="+dec(action.epoch)+" row="+dec(event.row)+
                     " at="+dec(at)+" token="+dec(q.best));
                say("TOK "+key+" "+dec(q.best));
                break;
            }
            case Notice::length: terminal(event,"length"); break;
            case Notice::stop: terminal(event,"stop"); break;
            case Notice::cancelled: terminal(event,"cancelled"); break;
            case Notice::reject: terminal(event,"rejected"); break;
            }
        }
    }
    void events(const Lease& action={}) {
        struct NoRow { uint32_t best,id[3]; float v[3]; };
        events(action,static_cast<const NoRow*>(nullptr),0,[](diagnostic::Trace&,uint32_t){});
    }
};
}  // namespace vegajet::hy41::slots
