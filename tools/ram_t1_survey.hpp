// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace vegajet::ds41_iq1m {
struct T1Input {
    std::vector<int32_t> ids;
    std::vector<float> rows;
    unsigned seen=0;
    bool open(const std::filesystem::path& path,unsigned max_tokens=16) {
        std::ifstream in(path,std::ios::binary);
        uint32_t header[2];
        if (!in.read(reinterpret_cast<char*>(header),8) || header[0]!=0x31415456 || header[1]<8 || header[1]>max_tokens) return false;
        ids.resize(header[1]); rows.resize(2*ids.size()*6144);
        return in.read(reinterpret_cast<char*>(ids.data()),4*ids.size()) &&
               in.read(reinterpret_cast<char*>(rows.data()),4*rows.size()) && in.peek()==EOF &&
               std::all_of(ids.begin(),ids.end(),[](int32_t t){return t>=0 && t<129280;}) &&
               std::all_of(rows.begin(),rows.end(),[](float v){return std::isfinite(v);});
    }
    bool gather(uint32_t layer,int32_t token,uint32_t pos,std::vector<float>& values) {
        if (pos>=ids.size() || ids[pos]!=token || pos!=seen/2 || layer!=(seen%2?14u:1u)) return false;
        auto first=rows.begin()+((seen%2)*ids.size()+pos)*6144;
        values.assign(first,first+6144); ++seen; return true;
    }
};
struct T1Survey {
    static constexpr std::array<const char*,4> names={"fit-code","fit-prose","test-code","test-prose"};
    T1Input text;
    std::array<T1Input,4> domain;
    bool open(const std::filesystem::path& root) {
        if (!text.open(root/"text.in")) return false;
        for (size_t i=0;i<names.size();i++) {
            if (!domain[i].open(root/(std::string(names[i])+".in"),4096)) return false;
            for (size_t j=0;j<i;j++) if (domain[j].ids==domain[i].ids) return false;
        }
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
