S='/srv/dev/projects/ds41-iq1m/noram/src/'
def sub(f,a,b,n=1):
    t=open(S+f).read(); assert t.count(a)==n,(f,a[:60],t.count(a)); open(S+f,'w').write(t.replace(a,b))
p=S+'core/ds41_iq1m_runtime.cpp'; x=open(p).read(); k=x.index('    init_rope_and_csa_topology();',x.index('bool Ds41Iq1mEngine::adopt_preloaded('))
x=x[:k]+'    if (const char* keep = std::getenv("VJ_IQ_EXPERT_KEEP"); keep && !set_expert_keep(keep, err)) return false;\n'+x[k:]; open(p,'w').write(x)
sub('core/ds41_iq1m_runtime.hpp','    void reset_sequence();\n','    void reset_sequence();\n    bool set_expert_keep(const char* path, std::string* err = nullptr);\n')
f='tools/ram_t1_decode.cpp'
sub(f,'i<(survey?6u:1u)','i<(survey?unsigned(data.names.size()+2):1u)')
sub(f,'(deadline-now)/(6-i)','(deadline-now)/(int(data.names.size())+2-int(i))')
sub(f,'const char* name=domain?data.names[i-2]:','const char* name=domain?data.names[i-2].c_str():')
sub(f,'if (domain) input=&data.domain[i-2];','if (domain) { input=&data.docs[data.jobs[i-2].second]; const auto& a=data.jobs[i-2].first; if (!engine.set_expert_keep(a.empty()?nullptr:a.c_str(),&err)) return false; }')
t=open(S+'tools/ram_t1_survey.hpp').read()
a=t.index('struct T1Survey {'); b=t.index('} // namespace')
t=t[:a]+'''// Documents (VJ_SURVEY_DOCS=a,b) crossed with expert keep lists (VJ_SURVEY_ARMS=name=path,full=).
struct T1Survey {
    std::vector<std::string> names;
    std::vector<std::pair<std::string,size_t>> jobs; // keep list, document
    T1Input text;
    std::vector<T1Input> docs;
    static std::vector<std::string> split(const char* env,const char* standard) {
        const char* v=std::getenv(env);
        std::stringstream in(v?v:standard); std::string s; std::vector<std::string> out;
        while (std::getline(in,s,',')) out.push_back(s);
        return out;
    }
    bool open(const std::filesystem::path& root) {
        if (!text.open(root/"text.in")) return false;
        const auto list=split("VJ_SURVEY_DOCS","fit-code,fit-prose,test-code,test-prose"), arms=split("VJ_SURVEY_ARMS","=");
        docs.resize(list.size());
        for (size_t i=0;i<list.size();i++) {
            if (!docs[i].open(root/(list[i]+".in"),4096)) return false;
            for (size_t j=0;j<i;j++) if (docs[j].ids==docs[i].ids) return false;
            for (const auto& a:arms) {
                const auto eq=a.find('=');
                if (eq==std::string::npos) return false;
                names.push_back((eq?a.substr(0,eq)+"@":std::string())+list[i]);
                jobs.push_back({a.substr(eq+1),i});
            }
        }
        return !names.empty();
    }
};
'''+t[b:]
t=t.replace('#include <vector>','#include <cstdlib>\n#include <sstream>\n#include <string>\n#include <utility>\n#include <vector>')
open(S+'tools/ram_t1_survey.hpp','w').write(t)
