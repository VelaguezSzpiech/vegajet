// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/test_common.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include "vegajet/autocut.hpp"
#include "vegajet/ir.hpp"
#include "vegajet/transport.hpp"
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sys/wait.h>
#include <vector>

struct Result { int rc; std::string text; };
Result run(const std::string& exe, std::vector<std::string> args) {
    int pipefd[2]; VJ_CHECK(pipe(pipefd)==0);
    pid_t pid=fork(); VJ_CHECK(pid>=0);
    if(!pid) {
        close(pipefd[0]); dup2(pipefd[1],STDOUT_FILENO); dup2(pipefd[1],STDERR_FILENO); close(pipefd[1]);
        // Metadata CLI must bypass GPU selection, even with an invalid environment selection.
        setenv("VJ_GPU_DEVICES","not-a-device",1);
        unsetenv("VEGAJET_CONFIG");
        args.insert(args.begin(),exe);
        std::vector<char*> argv; for(auto& a:args) argv.push_back(a.data()); argv.push_back(nullptr);
        execv(exe.c_str(),argv.data()); _exit(127);
    }
    close(pipefd[1]); std::string text; char buffer[4096];
    for(;;) { ssize_t n=read(pipefd[0],buffer,sizeof(buffer)); if(n<0 && errno==EINTR) continue; if(n<=0) break; text.append(buffer,size_t(n)); }
    close(pipefd[0]); int status=0; VJ_CHECK(waitpid(pid,&status,0)==pid && WIFEXITED(status));
    return {WEXITSTATUS(status),text};
}
int main(int argc,char** argv) {
    VJ_CHECK(argc==2);
    auto dir=std::filesystem::current_path()/("vjpack-cli-"+std::to_string(getpid()));
    VJ_CHECK(std::filesystem::create_directory(dir));
    const auto model=(dir/"tiny.GGUF").string();
    auto write_model=[&](bool complete) {
        vjtest::GgufWriter w;
        w.kv_str("general.architecture","llama");
        if(complete) {
            w.kv_u32("llama.block_count",1); w.kv_u32("llama.embedding_length",8);
            w.kv_u32("llama.attention.head_count",2); w.kv_u32("llama.attention.head_count_kv",1);
        }
        w.tensor("token_embd.weight",{8,8},1,std::vector<uint8_t>(128));
        auto bytes=w.build(); std::ofstream out(model,std::ios::binary); out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size()); VJ_CHECK(out.good());
    };
    write_model(true);
    const std::string exe=argv[1];
    auto result=run(exe,{"plan",model,"--cards","mi50-32:3","--json"});
    VJ_CHECK(result.rc==0);
    vegajet::json::Value doc; VJ_CHECK(vegajet::json::parse(result.text,doc));
    const auto* plan=doc.get("plan"); VJ_CHECK(plan && plan->get("estimated")->b && !plan->get("quality_measured")->b && !plan->get("placement_ready")->b);
    VJ_CHECK(doc.get("model_hash")->str.size()==64 && doc.get("hardware_hash")->str.size()==64);
    VJ_CHECK(plan->get("rank_share")->arr.size()==3);
    // The adapter must call the shared solver, not a second decision engine.
    vegajet::planning::ModelBudget budget;
    budget.name="GGUF metadata estimate"; budget.total_billion=64.0/1e9; budget.active_billion=budget.total_billion;
    budget.layers=1; budget.kv_kib_per_token=16.0/1024; budget.source_max_bpw=16;
    vegajet::HwProfile hw; VJ_CHECK(!vegajet::planning::inventory("mi50-32:3",hw));
    const auto direct=vegajet::planning::solve(budget,hw);
    VJ_CHECK(direct.prediction.has_value());
    VJ_CHECK(plan->get("prediction")->get("tok_s")->num==direct.prediction->tok_s);
    VJ_CHECK(plan->get("prediction")->get("quant")->str==direct.prediction->quant);
    VJ_CHECK(run(exe,{"plan",model}).text.find("CPU-only reference estimate")!=std::string::npos);
    auto cut=run(exe,{"autocut","--explain",model,"--json"});
    doc={};
    VJ_CHECK(cut.rc==0 && vegajet::json::parse(cut.text,doc));
    VJ_CHECK(doc.get("plan")->get("prediction")->get("tok_s")->num==direct.prediction->tok_s);
    auto example=run(exe,{"autocut","--explain"});
    VJ_CHECK((example.rc==0 || example.rc==1) && example.text.find("Catalog example: ornith-122b")!=std::string::npos);
    auto refused=run(exe,{"autocut","--explain","--model","llama-3.3-70b","--cards","mi50-16:1","--json"});
    doc={};
    VJ_CHECK(refused.rc==1 && vegajet::json::parse(refused.text,doc));
    VJ_CHECK(!doc.get("plan")->get("meets_estimated_targets")->b);
    VJ_CHECK(doc.get("plan")->get("error")->str=="NoPlan");
    for(auto args : std::vector<std::vector<std::string>>{{"plan",model,"--cards","bad"},{"plan",model,"--cards"},{"plan",model,"--context","-1"},{"autocut"},{"autocut","--explain","--unknown"},{"plan"}}) VJ_CHECK(run(exe,args).rc==2);
    VJ_CHECK(run(exe,{"plan",(dir/"missing.GGUF").string(),"--json"}).rc==1);
    write_model(false);
    auto invalid=run(exe,{"plan",model,"--json"}); VJ_CHECK(invalid.rc==2 && invalid.text.find("VJ_CONFIG")!=std::string::npos);
    std::filesystem::remove_all(dir);
    std::cout<<"vjpack CLI: synthetic GGUF, shared planner parity, AutoCut estimate/refusal, typed errors passed\n";
}
