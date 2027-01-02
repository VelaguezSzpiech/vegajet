// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only terminal-path probe. Never open production telemetry or a device.
#include "heat_frame.hpp"
#include <cassert>
#include <string>
#include <cerrno>

static thread_local int mode;
extern "C" ssize_t __real_read(int,void*,size_t);
extern "C" ssize_t __wrap_read(int fd, void* dst, size_t count) {
    if (mode==1) { errno=EINTR; return -1; }
    if (mode==2 || mode==3) {
        const auto stall=mode==2 ? 850000 : 560000;
        mode=0;
        struct stat initial{},current{};
        assert(!fstat(fd,&initial));
        puts("opened");
        fflush(stdout);
        usleep(stall);
        assert(!stat("heat",&current) && current.st_ino!=initial.st_ino);
    }
    return __real_read(fd,dst,count);
}
int main(int argc,char** argv) {
    assert(argc==2 && !setenv("HY41_HEAT","heat",1));
    hy41_heat::connect_diagnostic();
    std::string op=argv[1];
    if (op=="stress") {
        for(int it=0;it<50000;it++) hy41_heat::check();
        return 0;
    }
    if (op=="watch") hy41_heat::watchdog({});
    std::jthread watch;
    if (op=="delayed") { watch=std::jthread(hy41_heat::watchdog); mode=2; }
    if (op=="blocked") { watch=std::jthread(hy41_heat::watchdog); mode=1; }
    if (op=="overtaken" || op=="overtaken-solo" || op=="replaced") {
        hy41_heat::check();
        if (op!="overtaken-solo") watch=std::jthread(hy41_heat::watchdog);
        mode=3;
    }
    if (op=="reverse") {
        hy41_heat::check();
        puts("observed");
        fflush(stdout);
        usleep(100000);
    }
    if (op=="gap") {
        hy41_heat::check();
        puts("observed");
        fflush(stdout);
        usleep(850000);
    }
    if (op=="interrupt") mode=1;
    hy41_heat::check();
}
