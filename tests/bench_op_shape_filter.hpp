// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vjbench {

// The HSACO directory is positional. An optional selector is one conjunction
// of canonical key=value pairs, never a request to invent a new GPU fixture.
class ShapeFilter {
public:
    using Field = std::pair<std::string_view, std::string_view>;

    static ShapeFilter parse(int argc, char** argv, std::initializer_list<std::string_view> known_keys) {
        ShapeFilter filter;
        if (argc < 2 || !*argv[1] || std::string_view(argv[1]).substr(0, 2) == "--")
            throw std::invalid_argument("expected the built HSACO directory before --shape");
        if (argc == 2) return filter;
        if (argc != 3)
            throw std::invalid_argument("expected the built HSACO directory and at most one --shape=key=value,...");
        std::string_view input(argv[2]);
        constexpr std::string_view prefix = "--shape=";
        if (input.substr(0, prefix.size()) != prefix)
            throw std::invalid_argument("expected --shape=key=value,... after the HSACO directory");
        input.remove_prefix(prefix.size());
        for (;;) {
            const auto comma = input.find(',');
            const auto pair = input.substr(0, comma);
            const auto equals = pair.find('=');
            if (equals == 0 || equals == std::string_view::npos || !valid_value(pair.substr(equals + 1)))
                throw std::invalid_argument("malformed --shape selector; expected nonempty key=value pairs");
            const auto key = pair.substr(0, equals);
            bool known = false;
            for (const auto name : known_keys) known |= key == name;
            if (!known) throw std::invalid_argument("unknown --shape key: " + std::string(key));
            for (const auto& field : filter.fields_)
                if (field.first == key) throw std::invalid_argument("duplicate --shape key: " + std::string(key));
            filter.fields_.emplace_back(key, pair.substr(equals + 1));
            if (comma == std::string_view::npos) break;
            input.remove_prefix(comma + 1);
        }
        return filter;
    }

    size_t size() const { return fields_.size(); }

    bool matches(std::initializer_list<Field> actual) const {
        for (const auto& wanted : fields_) {
            bool found = false;
            for (const auto& field : actual)
                found |= std::string_view(wanted.first) == field.first && std::string_view(wanted.second) == field.second;
            if (!found) return false;
        }
        return true;
    }

private:
    static bool valid_value(std::string_view value) {
        if (value.empty()) return false;
        for (const char c : value)
            if (!(('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') || ('0' <= c && c <= '9') ||
                  c == '_' || c == '.' || c == '+' || c == '-')) return false;
        return true;
    }

    std::vector<std::pair<std::string, std::string>> fields_;
};

inline constexpr const char* shape_bool(bool value) { return value ? "true" : "false"; }

inline std::string shape_digest(std::string identity, const char* digest) {
    identity.pop_back(); // Replace the closing brace in the benchmark-owned JSON object.
    return identity + ",\"digest\":\"" + digest + "\"}";
}

inline void require_matching_shape(bool matched) {
    if (!matched) throw std::invalid_argument("--shape matched no benchmark fixture");
}

} // namespace vjbench
