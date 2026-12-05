// SPDX-License-Identifier: AGPL-3.0-only
// TreeWY parallel GDN verify reference: the chronological recurrence and its one-pass WY form.
#include "core/gdn_tree_verify.hpp"

#include <algorithm>
#include <cmath>

namespace vegajet::spec {
namespace {

bool validate(const GdnBatch& b, bool cap_width, std::string* err) {
    const auto fail = [err](const char* why) {
        if (err) *err = why;
        return false;
    };
    if (b.dk == 0 || b.dv == 0) return fail("gdn batch needs dk > 0 and dv > 0");
    if (cap_width && b.n > kGdnTreeWyMaxTokens) return fail("gdn tree-WY batch is wider than 13 tokens");
    if (b.s0.size() != size_t(b.dk) * size_t(b.dv)) return fail("S0 must hold dk*dv floats");
    if (b.q.size() != size_t(b.n) * size_t(b.dk) || b.k.size() != size_t(b.n) * size_t(b.dk))
        return fail("q and k must hold n*dk floats");
    if (b.v.size() != size_t(b.n) * size_t(b.dv)) return fail("v must hold n*dv floats");
    if (b.g.size() != b.n || b.beta.size() != b.n) return fail("g and beta must hold n floats");
    if (!std::isfinite(b.scale)) return fail("scale must be finite");
    return true;
}

// One chronological step of the whole head: decay the state, form pred = (decayed S)^T k_t, delta =
// beta_t (v_t - pred), add k_t delta^T and read o_t = scale * S^T q_t off the updated state. Columns of S
// are independent under the rank-1 update, so one pass over c finishes the column's output. s_in and s_out
// are distinct buffers; `delta` (optional) receives the update vector.
void step_chrono(const GdnBatch& b, uint32_t t, const float* s_in, float* s_out, float* out, float* delta) {
    const uint32_t dk = b.dk, dv = b.dv;
    const size_t stride = size_t(dk) * size_t(dv);
    const float decay = std::exp(b.g[t]);
    const float* k = b.k.data() + size_t(t) * dk;
    const float* q = b.q.data() + size_t(t) * dk;
    const float* v = b.v.data() + size_t(t) * dv;
    const float beta = b.beta[t];
    for (size_t i = 0; i < stride; ++i) s_out[i] = s_in[i] * decay;
    for (uint32_t c = 0; c < dv; ++c) {
        float pred = 0.0f;
        for (uint32_t r = 0; r < dk; ++r) pred += s_out[size_t(r) * dv + c] * k[r];
        const float d = beta * (v[c] - pred);
        for (uint32_t r = 0; r < dk; ++r) s_out[size_t(r) * dv + c] += k[r] * d;
        float o = 0.0f;
        for (uint32_t r = 0; r < dk; ++r) o += s_out[size_t(r) * dv + c] * q[r];
        out[c] = b.scale * o;
        if (delta) delta[c] = d;
    }
}

// Tokens 1..n-1 of a TreeWY batch in WY form, from the exact chronological state S_1 held in
// out->states[1]. Strictly lower A_ij = beta_i (G_i/G_j) (k_i . k_j) is nilpotent, so the Neumann series
// for (I + A)^-1 terminates after m = n-1 terms; forward substitution applies it to the value right-hand
// side (giving U) and to beta*K (giving W). Re-basing on S_1 is exact: folding token 0 into the base turns
// the j = 0 terms of every row into the G_1 decay of the base projection, so these u_i are the full-batch
// u_i. Accumulation is FP64, storage FP32.
void wy_tail(const GdnBatch& b, GdnVerify* out) {
    const uint32_t dk = b.dk, dv = b.dv, m = b.n - 1;
    const size_t stride = size_t(dk) * size_t(dv);
    const float* s1 = out->states.data() + stride;  // committed state after token 0

    // Cumulative decay of the chunk, relative to the S_1 base.
    std::vector<double> G(m, 1.0);
    double acc = 0.0;
    for (uint32_t i = 0; i < m; ++i) {
        acc += double(b.g[1 + i]);
        G[i] = std::exp(acc);
    }

    // Gram blocks, lower-triangular use only: kk[j*m+i] = k_j . k_i, kq[j*m+i] = k_j . q_i (local indices).
    std::vector<const float*> krow(m, nullptr);
    for (uint32_t j = 0; j < m; ++j) krow[j] = b.k.data() + size_t(1 + j) * dk;
    std::vector<double> kk(size_t(m) * m, 0.0), kq(size_t(m) * m, 0.0);
    for (uint32_t j = 0; j < m; ++j) {
        const float* kj = krow[j];
        for (uint32_t i = j; i < m; ++i) {
            const float* ki = b.k.data() + size_t(1 + i) * dk;
            const float* qi = b.q.data() + size_t(1 + i) * dk;
            double dkk = 0.0, dkq = 0.0;
            for (uint32_t r = 0; r < dk; ++r) {
                dkk += double(kj[r]) * double(ki[r]);
                dkq += double(kj[r]) * double(qi[r]);
            }
            kk[size_t(j) * m + i] = dkk;
            kq[size_t(j) * m + i] = dkq;
        }
    }

    // Root coupling of the key right-hand side: A_i0 = beta_i (G_i/G_0) (k_i . k_0). The value right-hand
    // side folds token 0 into the S_1 base (it is exactly the j = 0 term moved across), so U needs no root
    // column; W is a pure matrix quantity with nothing to fold it into, so its rows keep it and
    // (I + A) W = beta K holds over the whole batch.
    std::vector<double> k0dot(m, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        const float* ki = b.k.data() + size_t(1 + i) * dk;
        const float* k0 = b.k.data();
        double d = 0.0;
        for (uint32_t r = 0; r < dk; ++r) d += double(ki[r]) * double(k0[r]);
        k0dot[i] = d;
    }

    // Base projections through S_1: base_k[i][c] = (S_1^T k_i)[c], base_q[i][c] = (S_1^T q_i)[c].
    std::vector<double> base_k(size_t(m) * dv, 0.0), base_q(size_t(m) * dv, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        const float* ki = b.k.data() + size_t(1 + i) * dk;
        const float* qi = b.q.data() + size_t(1 + i) * dk;
        double* pk = base_k.data() + size_t(i) * dv;
        double* pq = base_q.data() + size_t(i) * dv;
        for (uint32_t r = 0; r < dk; ++r) {
            const double kr = ki[r];
            const double qr = qi[r];
            const float* srow = s1 + size_t(r) * dv;
            for (uint32_t c = 0; c < dv; ++c) {
                pk[c] += kr * srow[c];
                pq[c] += qr * srow[c];
            }
        }
    }

    std::vector<double> U(size_t(m) * dv, 0.0), W(size_t(m) * dk, 0.0);
    std::vector<double> arow(m, 0.0), sacc(stride, 0.0);
    float* st = out->states.data();
    for (uint32_t i = 0; i < m; ++i) {
        const uint32_t t = 1 + i;  // absolute token index
        const double bi = double(b.beta[t]);
        for (uint32_t j = 0; j < i; ++j) arow[j] = bi * (G[i] / G[j]) * kk[size_t(j) * m + i];

        // (I + A) U = beta (V - diag(G) K S_1^T), row i: forward substitution over j < i.
        const float* vi = b.v.data() + size_t(t) * dv;
        const float* ki = b.k.data() + size_t(t) * dk;
        double* ui = U.data() + size_t(i) * dv;
        double* wi = W.data() + size_t(i) * dk;
        for (uint32_t c = 0; c < dv; ++c) {
            double r = bi * (double(vi[c]) - G[i] * base_k[size_t(i) * dv + c]);
            for (uint32_t j = 0; j < i; ++j) r -= arow[j] * U[size_t(j) * dv + c];
            ui[c] = r;
        }
        // (I + A) W = beta K, same substitution on the key right-hand side, root column included:
        // A_i0 * W_0 with A_i0 = beta_i G_i (k_i . k_0) and W_0 = beta_0 k_0.
        for (uint32_t r = 0; r < dk; ++r) {
            double w = bi * double(ki[r]) - bi * G[i] * k0dot[i] * double(out->w[r]);
            for (uint32_t j = 0; j < i; ++j) w -= arow[j] * W[size_t(j) * dk + r];
            wi[r] = w;
        }

        // S_t = G_t S_1 + sum_{j<=i} (G_i/G_j) k_j u_j^T, accumulated in FP64 and stored once.
        for (uint32_t r = 0; r < dk; ++r) {
            const float* srow = s1 + size_t(r) * dv;
            double* arow_s = sacc.data() + size_t(r) * dv;
            for (uint32_t c = 0; c < dv; ++c) arow_s[c] = G[i] * srow[c];
        }
        for (uint32_t j = 0; j <= i; ++j) {
            const double f = G[i] / G[j];
            const float* kj = krow[j];
            const double* uj = U.data() + size_t(j) * dv;
            for (uint32_t c = 0; c < dv; ++c) {
                const double ujc = f * uj[c];
                for (uint32_t r = 0; r < dk; ++r) sacc[size_t(r) * dv + c] += double(kj[r]) * ujc;
            }
        }
        float* sT = st + size_t(t + 1) * stride;
        for (size_t e = 0; e < stride; ++e) sT[e] = float(sacc[e]);

        // o_t = scale ( G_t (S_1^T q_t) + sum_{j<=i} (G_i/G_j) (k_j . q_t) u_j ).
        float* ot = out->out.data() + size_t(t) * dv;
        for (uint32_t c = 0; c < dv; ++c) {
            double o = G[i] * base_q[size_t(i) * dv + c];
            for (uint32_t j = 0; j <= i; ++j) o += (G[i] / G[j]) * kq[size_t(j) * m + i] * U[size_t(j) * dv + c];
            ot[c] = float(double(b.scale) * o);
        }

        for (uint32_t c = 0; c < dv; ++c) out->u[size_t(t) * dv + c] = float(ui[c]);
        for (uint32_t r = 0; r < dk; ++r) out->w[size_t(t) * dk + r] = float(wi[r]);
    }
}

}  // namespace

bool gdn_chrono(const GdnBatch& b, GdnVerify* out, std::string* err) {
    if (!out) {
        if (err) *err = "gdn_chrono needs an output";
        return false;
    }
    if (!validate(b, /*cap_width=*/false, err)) return false;
    const size_t stride = size_t(b.dk) * size_t(b.dv);
    out->dk = b.dk;
    out->dv = b.dv;
    out->n = b.n;
    out->out.assign(size_t(b.n) * b.dv, 0.0f);
    out->states.assign(size_t(b.n + 1) * stride, 0.0f);
    out->u.clear();
    out->w.clear();
    std::copy(b.s0.begin(), b.s0.end(), out->states.begin());
    float* st = out->states.data();
    for (uint32_t t = 0; t < b.n; ++t)
        step_chrono(b, t, st + size_t(t) * stride, st + size_t(t + 1) * stride,
                    out->out.data() + size_t(t) * b.dv, nullptr);
    return true;
}

bool gdn_tree_wy(const GdnBatch& b, GdnVerify* out, std::string* err) {
    if (!out) {
        if (err) *err = "gdn_tree_wy needs an output";
        return false;
    }
    if (!validate(b, /*cap_width=*/true, err)) return false;
    const size_t stride = size_t(b.dk) * size_t(b.dv);
    out->dk = b.dk;
    out->dv = b.dv;
    out->n = b.n;
    out->out.assign(size_t(b.n) * b.dv, 0.0f);
    out->states.assign(size_t(b.n + 1) * stride, 0.0f);
    out->u.assign(size_t(b.n) * b.dv, 0.0f);
    out->w.assign(size_t(b.n) * b.dk, 0.0f);
    std::copy(b.s0.begin(), b.s0.end(), out->states.begin());
    if (b.n == 0) return true;

    float* st = out->states.data();
    // Token 0 on the chronological path, verbatim: prefix a = 0 is S0 and a = 1 is bit-identical to
    // gdn_chrono, which is the common single-token accept and needs no rounding argument at all.
    step_chrono(b, 0, st, st + stride, out->out.data(), out->u.data());
    for (uint32_t r = 0; r < b.dk; ++r) out->w[r] = b.beta[0] * b.k[r];  // W row 0 = T_00 beta_0 k_0

    if (b.n > 1) wy_tail(b, out);
    return true;
}

bool gdn_single_write_verify(const GdnBatch& b, GdnSingleWrite* out, std::string* err) {
    if (!out) {
        if (err) *err = "gdn_single_write_verify needs an output";
        return false;
    }
    if (!validate(b, /*cap_width=*/false, err)) return false;
    if (b.n > kGdnSingleWriteMaxTokens) {
        if (err) *err = "single-write verify width " + std::to_string(b.n) + " exceeds " + std::to_string(kGdnSingleWriteMaxTokens);
        return false;
    }
    const size_t stride = size_t(b.dk) * size_t(b.dv);
    out->dk = b.dk;
    out->dv = b.dv;
    out->n = b.n;
    out->out.assign(size_t(b.n) * b.dv, 0.0f);
    std::vector<float> ping(b.s0), pong(stride);  // scratch: S0 read once, then stepped in place
    for (uint32_t t = 0; t < b.n; ++t) {
        step_chrono(b, t, ping.data(), pong.data(), out->out.data() + size_t(t) * b.dv, nullptr);
        ping.swap(pong);
    }
    out->s_full = std::move(ping);
    out->state_writes = 1;
    return true;
}

bool gdn_single_write_commit(const GdnBatch& b, const GdnSingleWrite& r, uint32_t a, std::vector<float>* dst,
                             uint32_t* replayed) {
    const size_t stride = size_t(b.dk) * size_t(b.dv);
    if (!dst || a > r.n || r.n != b.n || r.dk != b.dk || r.dv != b.dv || r.s_full.size() != stride ||
        b.s0.size() != stride)
        return false;
    if (a == r.n) {
        *dst = r.s_full;
        if (replayed) *replayed = 0;
        return true;
    }
    std::vector<float> ping(b.s0), pong(stride), o(b.dv);
    for (uint32_t t = 0; t < a; ++t) {
        step_chrono(b, t, ping.data(), pong.data(), o.data(), nullptr);
        ping.swap(pong);
    }
    *dst = std::move(ping);
    if (replayed) *replayed = a;
    return true;
}

bool gdn_commit_prefix(const GdnVerify& r, uint32_t a, std::vector<float>* dst) {
    if (!dst) return false;
    const size_t stride = r.stride();
    if (a > r.n || stride == 0) return false;
    if (r.states.size() != size_t(r.n + 1) * stride) return false;
    dst->assign(r.states.begin() + size_t(a) * stride, r.states.begin() + size_t(a + 1) * stride);
    return true;
}

}  // namespace vegajet::spec
