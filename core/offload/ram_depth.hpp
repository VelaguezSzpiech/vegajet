// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_dispatch.hpp"
#include <array>
#include <cmath>

namespace vegajet::ram {
// One target verify block. Costs are cumulative by prefix across layers,
// including the mandatory root even if every proposed token is rejected.
template<size_t Rows=6,size_t Top=6,size_t Ranks=3,size_t Experts=384>
struct VerifyTraffic {
    using Load=std::array<size_t,Ranks>;
    std::array<Load,Rows> bytes{};
    std::array<double,Rows> link_us{};
    std::array<size_t,Rows> cold{};
    std::array<uint32_t,Rows*Top> ids{}, index{};
    size_t rows=0, layers=0;

    // Router order is preserved via index[row*Top+choice]. Batch::data()
    // holds contiguous groups of Ranks leases; submit again only after complete.
    Result submit(Batch& b,uint32_t layer,const uint32_t* route,size_t n,
                  const std::array<double,Ranks>& gbps) {
        if (!route || !n || n>Rows || (rows && rows!=n) || b.tp()!=Ranks) return Result::invalid;
        for (auto r:gbps) if (!(r>0) || !std::isfinite(r)) return Result::invalid;
        std::array<uint32_t,Experts> seen{};
        std::array<size_t,Rows> end{};
        size_t count=0;
        for (size_t j=0;j<n*Top;j++) {
            auto e=route[j];
            if (e>=Experts) return Result::invalid;
            if (!seen[e]) { ids[count]=e; seen[e]=uint32_t(++count); }
            index[j]=seen[e]-1;
            end[j/Top]=count;
        }
        std::array<size_t,Rows*Top*Ranks> misses{};
        auto rc=b.submit(layer,ids.data(),count,misses.data());
        if (rc!=Result::ok) return rc;
        account(n,end,misses,gbps);
        return Result::ok;
    }

    // Also used by the split dispatcher. end[d] is the number of unique
    // nonpermanent jobs introduced through row d (or all jobs if joined).
    bool account(size_t n,const std::array<size_t,Rows>& end,
                 const std::array<size_t,Rows*Top*Ranks>& misses,
                 const std::array<double,Ranks>& gbps) {
        if (!n || n>Rows || (rows && rows!=n)) return false;
        for (auto r:gbps) if (!(r>0) || !std::isfinite(r)) return false;
        for (size_t j=0;j<n;j++) if (end[j]>Top*(j+1) || (j && end[j]<end[j-1])) return false;
        rows=n; ++layers;
        size_t pos=0,num=0;
        Load load{};
        for (size_t d=0;d<n;d++) {
            for (;pos<end[d];pos++) {
                bool moved=false;
                for (size_t r=0;r<Ranks;r++) {
                    size_t m=misses[pos*Ranks+r];
                    load[r]+=m;
                    moved|=m!=0;
                }
                num+=moved;
            }
            cold[d]+=num;
            double us=0;
            for (size_t r=0;r<Ranks;r++) {
                bytes[d][r]+=load[r];
                us=std::max(us,load[r]/(1000.*gbps[r]));
            }
            link_us[d]+=us; // max per layer, not max across a whole token
        }
        return true;
    }
};

// One calibrated table per resident layout and workload. Compare whole
// configurations offline. No mid-decode weight swap or unverified output.
template<size_t Rows=6>
class Depth {
    struct Sample { double fixed=0, wait=0, accept=0; size_t times=0, trials=0; };
    std::array<Sample,Rows> table{};
  public:
    struct Choice { size_t depth=0; double us_per_token=0; };
    // Feed the actual full draft+check wall and the part spent waiting on
    // demand. Calibrate shorter prefixes from observed union cost ratios;
    // never extrapolate compute for a depth we did not time.
    template<size_t Top,size_t Ranks,size_t Experts>
    bool record(const VerifyTraffic<Rows,Top,Ranks,Experts>& t,size_t accepted,
                double wall_us,double wait_us) {
        if (!t.layers || !t.rows || t.rows>Rows || accepted>=t.rows || !(wall_us>0) ||
            !std::isfinite(wall_us) || !(wait_us>=0 && wait_us<=wall_us)) return false;
        auto& actual=table[t.rows-1];
        actual.fixed+=(wall_us-wait_us-actual.fixed)/double(++actual.times);
        for (size_t d=0;d<t.rows;d++) {
            auto& s=table[d];
            double portion=t.link_us[t.rows-1]>0 ? t.link_us[d]/t.link_us[t.rows-1] : 1;
            s.wait+=(wait_us*portion-s.wait)/double(++wait_counts[d]);
            // Conditional on reaching this slot, not on all proposed rows.
            if (d && d-1<=accepted) s.accept+=(double(d<=accepted)-s.accept)/double(++s.trials);
        }
        return true;
    }
    Choice choose(size_t cap=Rows-1,size_t minimum=8) const {
        Choice best;
        if (!minimum || table[0].times<minimum) return best;
        double reach=1,tokens=1;
        for (size_t d=0;d<Rows && d<=cap;d++) {
            auto& s=table[d];
            if (d) {
                if (s.trials<minimum) break;
                reach*=s.accept;
                tokens+=reach;
            }
            if (s.times<minimum) continue;
            double unit=(s.fixed+s.wait)/tokens;
            if (!d || unit<best.us_per_token) best={d,unit};
        }
        return best;
    }
  private:
    std::array<size_t,Rows> wait_counts{};
};
} // namespace vegajet::ram
