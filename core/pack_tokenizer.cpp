// SPDX-License-Identifier: AGPL-3.0-only
#include "core/pack_tokenizer.hpp"
#include "core/json_lite.hpp"

#include <cmath>
#include <fstream>
#include <iterator>

namespace vegajet::bpe {

bool load_pack_tokenizer(const std::string& dir, const std::string& arch, Tokenizer& tok, std::string* err) {
    auto fail = [&](const char* why) { if (err) *err = dir + "/tokenizer.json: " + why; return false; };
    std::ifstream in(dir + "/tokenizer.json", std::ios::binary);
    if (!in) return fail("cannot open");
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    json::Value root;
    if (!json::parse(text, root) || !root.is_object()) return fail("invalid JSON");
    const auto* model = root.get("model");
    const auto* vocab = model ? model->get("vocab") : nullptr;
    if (!vocab || !vocab->is_object() || vocab->obj.empty()) return fail("missing model.vocab");
    auto token_id = [](const json::Value* v) -> int32_t {
        return v && v->is_number() && v->num >= 0 && v->num < (1 << 20) && std::floor(v->num) == v->num
            ? static_cast<int32_t>(v->num) : -1;
    };
    Vocab v;
    v.model = "gpt2";
    v.pre = "deepseek-v3";
    v.architecture = arch;
    auto add = [&](int32_t id, const std::string& token, int32_t type) {
        if (static_cast<size_t>(id) >= v.tokens.size()) {
            v.tokens.resize(id + 1);
            v.types.resize(id + 1, 1);
        }
        v.tokens[id] = token;
        v.types[id] = type;
    };
    for (const auto& kv : vocab->obj) {
        const int32_t id = token_id(&kv.second);
        if (id < 0) return fail("invalid vocab id");
        add(id, kv.first, 1);
    }
    if (const auto* added = root.get("added_tokens"); added && added->is_array()) {
        for (const auto& t : added->arr) {
            const int32_t id = token_id(t.get("id"));
            const auto* content = t.get("content");
            if (id < 0 || !content || !content->is_string()) return fail("invalid added token");
            const auto* sp = t.get("special");
            add(id, content->str, sp && sp->is_bool() && sp->b ? 3 : 4);
            if (content->str == "<｜begin▁of▁sentence｜>") v.bos = id;
            if (content->str == "<｜end▁of▁sentence｜>") v.eos = id;
        }
    }
    if (const auto* merges = model->get("merges"); merges && merges->is_array()) {
        for (const auto& m : merges->arr) {
            if (m.is_string()) v.merges.push_back(m.str);
            else if (m.is_array() && m.arr.size() == 2 && m.arr[0].is_string() && m.arr[1].is_string())
                v.merges.push_back(m.arr[0].str + ' ' + m.arr[1].str);
        }
    }
    v.add_bos = v.bos >= 0;
    return tok.load(std::move(v), err);
}

} // namespace vegajet::bpe
