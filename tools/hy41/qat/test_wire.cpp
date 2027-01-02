// SPDX-License-Identifier: AGPL-3.0-only
// Parse prepared English requests via the staged host protocol; never start the engine.
#include "tools/hy41_q07.hpp"
#include "core/hy41_serve.hpp"
#include <cassert>
#include <iostream>
using namespace vegajet::hy41;
int main(int argc, char** argv) {
    assert(argc>1);
    for(int i=1;i<argc;++i) {
        std::string dir=argv[i];
        std::ifstream in(dir+"/wire");
        std::string wire;
        assert(std::getline(in,wire));
        wire+='\n';
        int fd[2];
        assert(pipe(fd)==0 && wire.size()<4096);
        assert(write(fd[1],wire.data(),wire.size())==ssize_t(wire.size()));
        Serve server;
        Serve::Request req;
        assert(server.open(std::to_string(fd[0])+":"+std::to_string(fd[1])));
        int polls=0;
        assert(server.next(req,262144,[&]{return ++polls>1;}));
        assert(req.fresh && !req.ram && !req.drafts && req.gen==192 && req.tokens.size()<512);
        assert((req.stop==std::vector<uint32_t>{120025,120000}));
        setenv("HY41_Q07_PRIVATE_DIR",dir.c_str(),1);
        q07::Capture tap;
        tap.begin(req.id,req.tokens,req.gen,true);
        assert(tap.active && tap.rows.empty());
        std::cout<<req.id<<" native parse and request match, no inference\n";
        close(fd[0]); close(fd[1]);
    }
}
