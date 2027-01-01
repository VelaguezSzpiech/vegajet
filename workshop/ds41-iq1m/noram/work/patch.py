import re
S='/srv/dev/projects/ds41-iq1m/noram/src/'
def sub(f,a,b,n=1):
    t=open(S+f).read(); assert t.count(a)==n,(f,a[:60],t.count(a)); open(S+f,'w').write(t.replace(a,b))
sub('core/ds41_iq1m_runtime.cpp','        adopt_f32(p + "exp_probs_b.bias", lh.router_bias);\n','''        adopt_f32(p + "exp_probs_b.bias", lh.router_bias);
        lh.router_bias_full = lh.router_bias;
''')
sub('core/ds41_iq1m_runtime.cpp','void Ds41Iq1mEngine::issue_next_layer_guesses(','''// Restrict routing to a keep list (lines "layer expert bytes keep"). Dropped experts get a
// selection bias of -30: sigma is at most sqrt(40), so they can never win, and |bias|<=40 keeps
// the exact screen valid. Weights of the chosen six are computed as before. nullptr: all experts.
bool Ds41Iq1mEngine::set_expert_keep(const char* path, std::string* err) {
    const auto& m = plan_.meta;
    std::vector<uint8_t> keep;
    if (path) {
        keep.assign(size_t(m.n_layers) * m.n_experts, 2);
        std::ifstream in(path);
        size_t l, e, bytes, n = 0;
        int k;
        while (in >> l >> e >> bytes >> k) {
            if (l >= m.n_layers || e >= m.n_experts || (k != 0 && k != 1) || keep[l * m.n_experts + e] != 2)
                return set_err(err, "invalid expert keep list");
            keep[l * m.n_experts + e] = uint8_t(k); ++n;
        }
        if (!in.eof() || n != keep.size()) return set_err(err, "incomplete expert keep list");
    }
    for (uint32_t l = 0; l < m.n_layers; ++l) {
        auto& lh = layer_h_[l];
        if (lh.router_bias_full.size() != m.n_experts) return set_err(err, "expert keep list needs router biases");
        uint32_t left = m.n_experts;
        auto bias = lh.router_bias_full;
        if (path) for (uint32_t e = 0; e < m.n_experts; ++e)
            if (!keep[size_t(l) * m.n_experts + e]) { bias[e] = -30.0f; --left; }
        if (left < m.top_k) return set_err(err, "expert keep list leaves too few experts");
        lh.router_bias = std::move(bias);
    }
    std::fprintf(stderr, "EXPERT KEEP %s\\n", path ? path : "all");
    return true;
}

void Ds41Iq1mEngine::issue_next_layer_guesses(''')
sub('core/ds41_iq1m_runtime.hpp','        std::vector<float> router_bias;\n','        std::vector<float> router_bias, router_bias_full;\n')
