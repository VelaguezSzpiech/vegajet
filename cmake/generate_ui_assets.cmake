# SPDX-License-Identifier: AGPL-3.0-only
# Turns the three VJ-215 ui/ assets into a C++ header of byte arrays (cmake -P script).
#
# Invoked at build time by cmake/lanes/ui_embed.cmake with:
#   -DVJ_UI_DIR=<source>/ui -DVJ_UI_OUT=<build>/generated/ui_assets.hpp -DVJ_UI_ETAG=<ui-...>
#
# file(READ ... HEX) is used instead of raw string literals so an asset can never break the C++ syntax
# (no delimiter collision, no encoding assumption) and the emitted bytes are exactly the file bytes.
# The header is only rewritten when its content changes, so editing an unrelated file does not force a
# server.cpp rebuild.

if(NOT VJ_UI_DIR OR NOT VJ_UI_OUT OR NOT VJ_UI_ETAG)
    message(FATAL_ERROR "generate_ui_assets: VJ_UI_DIR, VJ_UI_OUT and VJ_UI_ETAG are required")
endif()

# 32 bytes (64 hex characters) per line.
function(vj_ui_bytes source indent out_var)
    if(NOT EXISTS "${source}")
        message(FATAL_ERROR "generate_ui_assets: missing asset ${source}")
    endif()
    file(READ "${source}" hex HEX)
    string(LENGTH "${hex}" hex_len)
    if(hex_len EQUAL 0)
        message(FATAL_ERROR "generate_ui_assets: empty asset ${source}")
    endif()
    set(body "")
    set(pos 0)
    while(pos LESS hex_len)
        math(EXPR take "${hex_len} - ${pos}")
        if(take GREATER 64)
            set(take 64)
        endif()
        string(SUBSTRING "${hex}" ${pos} ${take} chunk)
        string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1, " chunk "${chunk}")
        string(REGEX REPLACE ", $" "," chunk "${chunk}")
        string(APPEND body "${indent}${chunk}\n")
        math(EXPR pos "${pos} + ${take}")
    endwhile()
    set(${out_var} "${body}" PARENT_SCOPE)
endfunction()

vj_ui_bytes("${VJ_UI_DIR}/index.html" "    " VJ_UI_INDEX_BYTES)
vj_ui_bytes("${VJ_UI_DIR}/app.js" "    " VJ_UI_APP_BYTES)
vj_ui_bytes("${VJ_UI_DIR}/style.css" "    " VJ_UI_CSS_BYTES)

set(VJ_UI_HEADER "// SPDX-License-Identifier: AGPL-3.0-only
// Generated from ui/ by cmake/generate_ui_assets.cmake at build time. Do not edit; edit the asset.
#pragma once
#include <cstddef>

namespace vegajet::ui {

struct Asset {
    const char* path;        // exact request path (no prefixes, no globs)
    const char* ctype;       // Content-Type to answer with
    const unsigned char* data;
    std::size_t size;
};

inline constexpr unsigned char kIndexHtml[] = {
${VJ_UI_INDEX_BYTES}};

inline constexpr unsigned char kAppJs[] = {
${VJ_UI_APP_BYTES}};

inline constexpr unsigned char kStyleCss[] = {
${VJ_UI_CSS_BYTES}};

inline constexpr char kEtag[] = \"${VJ_UI_ETAG}\";

// Every alias is an exact match; nothing is joined from the request, so a request can never read a file.
inline constexpr Asset kAssets[] = {
    {\"/\",             \"text/html; charset=utf-8\",        kIndexHtml, sizeof(kIndexHtml)},
    {\"/index.html\",   \"text/html; charset=utf-8\",        kIndexHtml, sizeof(kIndexHtml)},
    {\"/ui/\",          \"text/html; charset=utf-8\",        kIndexHtml, sizeof(kIndexHtml)},
    {\"/ui/index.html\", \"text/html; charset=utf-8\",       kIndexHtml, sizeof(kIndexHtml)},
    {\"/app.js\",       \"text/javascript; charset=utf-8\",  kAppJs,     sizeof(kAppJs)},
    {\"/ui/app.js\",    \"text/javascript; charset=utf-8\",  kAppJs,     sizeof(kAppJs)},
    {\"/style.css\",    \"text/css; charset=utf-8\",         kStyleCss,  sizeof(kStyleCss)},
    {\"/ui/style.css\", \"text/css; charset=utf-8\",         kStyleCss,  sizeof(kStyleCss)},
};

}  // namespace vegajet::ui
")

set(existing "")
if(EXISTS "${VJ_UI_OUT}")
    file(READ "${VJ_UI_OUT}" existing)
endif()
if(NOT existing STREQUAL VJ_UI_HEADER)
    file(WRITE "${VJ_UI_OUT}" "${VJ_UI_HEADER}")
    message(STATUS "ui_embed: wrote ${VJ_UI_OUT}")
endif()
