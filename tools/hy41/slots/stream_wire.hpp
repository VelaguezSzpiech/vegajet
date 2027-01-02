// SPDX-License-Identifier: AGPL-3.0-only
// Strict subset of the native GEN and STOP protocol for independent raw
// requests. The client assigns strictly increasing IDs under its write lock.
#pragma once
#include "stream.hpp"
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace vegajet::hy41::slots {
class StreamWire {
    static constexpr size_t limit = 7u * SlotOwner::context + 256u;
    std::string input_;
    int in_, out_;

    template<class T> static T number(std::string_view s) {
        T x{};
        const auto [end,error] = std::from_chars(s.begin(),s.end(),x);
        if (error!=std::errc{} || end!=s.end() || (s.size()>1 && s.front()=='0'))
            throw std::invalid_argument("invalid private frame number");
        return x;
    }
    static std::string_view part(std::string_view& line, char separator=' ') {
        const auto k=line.find(separator);
        if (k==std::string_view::npos || !k) throw std::invalid_argument("missing private field");
        const auto value=line.substr(0,k);
        line.remove_prefix(k+1);
        return value;
    }
public:
    StreamWire(int in, int out): in_(in), out_(out) {
        if (in<3 || out<3 || in==out) throw std::invalid_argument("invalid private pipe pair");
    }
    static StreamWire pipes(std::string_view pair) {
        const auto in=number<int>(part(pair,':'));
        const auto out=number<int>(pair);
        struct stat src{}, dst{};
        if (::fstat(in,&src) || ::fstat(out,&dst) || !S_ISFIFO(src.st_mode) || !S_ISFIFO(dst.st_mode) ||
            (src.st_dev==dst.st_dev && src.st_ino==dst.st_ino) ||
            (::fcntl(in,F_GETFL)&(O_ACCMODE|O_NONBLOCK))!=O_RDONLY ||
            (::fcntl(out,F_GETFL)&(O_ACCMODE|O_NONBLOCK))!=O_WRONLY)
            throw std::invalid_argument("need two separate blocking pipes");
        return StreamWire(in,out);
    }
    static void command(SlotOwner& owner, std::string_view line) {
        if (line.empty() || line.size()>limit) throw std::invalid_argument("invalid private message length");
        const auto kind=part(line);
        if (kind=="STOP") { owner.cancel(number<uint64_t>(line)); return; }
        if (kind!="GEN") throw std::invalid_argument("invalid private command");
        StreamRequest q;
        q.id=number<uint64_t>(part(line));
        q.budget=number<uint32_t>(part(line));
        if (part(line)!="0") throw std::invalid_argument("private mode requires raw verification");
        auto stops=part(line);
        while (stops.find(',')!=std::string_view::npos) {
            q.stop.push_back(number<uint32_t>(part(stops,',')));
            if (q.stop.size()>=4) throw std::invalid_argument("too many stops");
        }
        q.stop.push_back(number<uint32_t>(stops));
        q.first=number<uint32_t>(part(line));
        if (q.first>=SlotOwner::context) throw std::invalid_argument("invalid prompt limit");
        q.tokens.reserve(q.first);
        for (uint32_t i=0;i<q.first;++i) q.tokens.push_back(number<uint32_t>(part(line)));
        if (line!="off") throw std::invalid_argument("private mode requires cold prompts");
        owner.enqueue(std::move(q));
    }
    // Process a bounded amount at a time so an incoming stream cannot starve
    // decoders. Returns false on peer EOF. No partial frame becomes a request.
    bool poll_commands(SlotOwner& owner, int wait_ms) {
        constexpr size_t block=65536;
        unsigned messages=0;
        for (unsigned reads=0; ; ++reads) {
            size_t end;
            while ((end=input_.find('\n'))!=std::string::npos) {
                command(owner,std::string_view(input_).substr(0,end));
                input_.erase(0,end+1);
                if (++messages>=32) return true;
            }
            if (input_.size()>limit) throw std::invalid_argument("unbounded private pipe frame");
            if (reads==8) break;
            pollfd p{in_,POLLIN,0};
            const int ready=::poll(&p,1,reads || messages ? 0 : wait_ms);
            if (!ready || (ready<0 && errno==EINTR)) break;
            if (ready<0 || (p.revents&(POLLERR|POLLNVAL))) throw std::runtime_error("private pipe poll");
            char buf[block];
            const auto got=::read(in_,buf,sizeof buf);
            if (got<0 && errno==EINTR) break;
            if (got<0) throw std::runtime_error("private pipe read");
            if (!got) {
                if (!input_.empty()) throw std::runtime_error("partial request before EOF");
                return false;
            }
            input_.append(buf,size_t(got));
        }
        return true;
    }
    void send(const std::string& line) const {
        if (line.size()>=512 || line.find('\n')!=std::string::npos)
            throw std::invalid_argument("invalid private output frame");
        const auto frame=line+'\n';
        pollfd p{out_,POLLOUT,0};
        if (::poll(&p,1,2000)!=1 || p.revents!=POLLOUT ||
            ::write(out_,frame.data(),frame.size())!=ssize_t(frame.size()))
            throw std::runtime_error("private pipe blocked or closed");
    }
};
}  // namespace vegajet::hy41::slots
