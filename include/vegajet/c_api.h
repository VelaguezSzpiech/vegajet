// SPDX-License-Identifier: AGPL-3.0-only
/*
 * VegaJet C ABI — DRAFT, NOT FROZEN.
 *
 * This header is the VJ-221 design draft for `libvegajet`. It documents the
 * intended v1 surface from docs/specs/DOCKING_SDK.md; the symbols are NOT
 * exported by the current tree and may change before the `sdk-v1` tag. Do not
 * ship a binary against it yet. The network API (docs/api/openapi.yaml) is the
 * stable docking boundary today.
 *
 * ABI rules for the frozen version:
 *   - every input struct starts with `uint32_t size` (set by the caller to
 *     sizeof the struct); unknown trailing fields read as zero;
 *   - handles are opaque and owned by the caller after a successful open;
 *   - strings returned by the library are freed with vj_string_free();
 *   - callbacks must not call back into the same handle;
 *   - only the major version may break the ABI.
 */
#ifndef VEGAJET_C_API_H
#define VEGAJET_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VJ_API_VERSION_MAJOR 0u
#define VJ_API_VERSION_MINOR 1u
#define VJ_API_VERSION_PATCH 0u
#define VJ_API_VERSION ((VJ_API_VERSION_MAJOR << 16) | (VJ_API_VERSION_MINOR << 8) | VJ_API_VERSION_PATCH)
#define VJ_DRAFT 1

typedef struct vj_handle vj_handle;

typedef enum vj_status {
    VJ_OK = 0,
    VJ_ERR_INVALID_ARGUMENT = -1,
    VJ_ERR_UNSUPPORTED = -2,
    VJ_ERR_IO = -3,
    VJ_ERR_NO_DEVICE = -4,
    VJ_ERR_OUT_OF_MEMORY = -5,
    VJ_ERR_BUSY = -6,
    VJ_ERR_CANCELLED = -7,
    VJ_ERR_INTERNAL = -8
} vj_status;

typedef enum vj_quant {
    VJ_QUANT_AUTO = 0,
    VJ_QUANT_BF16 = 1,
    VJ_QUANT_Q8 = 2,
    VJ_QUANT_Q5 = 3,
    VJ_QUANT_Q4 = 4
} vj_quant;

/* ---------------------------------------------------------------- open / load */
typedef struct vj_open_options {
    uint32_t size;             /* sizeof(vj_open_options) */
    const char *model_path;    /* model file; never owned by the library */
    const char *model_id;      /* optional display id; NULL = derive from path */
    uint32_t device_index;     /* 0-based card index */
    uint32_t context_length;   /* 0 = model default */
    uint32_t flags;            /* reserved, must be 0 */
} vj_open_options;

typedef struct vj_plan_request {
    uint32_t size;             /* sizeof(vj_plan_request) */
    uint32_t context_length;
    uint32_t target_tokens;    /* KV budget hint; 0 = context_length */
    vj_quant quant;            /* VJ_QUANT_AUTO lets the planner choose */
    float quality_floor;       /* e.g. 0.98 of the reference suite */
    float speed_floor;         /* e.g. 0.90 of the reference tok/s */
    uint32_t flags;            /* reserved, must be 0 */
} vj_plan_request;

typedef struct vj_plan_result {
    uint32_t size;             /* set by the caller before vj_plan() */
    uint32_t prune_permille;   /* experts pruned, per mille (0..500) */
    uint64_t vram_bytes;       /* predicted hot-set bytes */
    uint64_t ram_bytes;        /* predicted cold-set bytes */
    float predicted_quality;   /* fraction of the reference suite */
    float predicted_tok_s;
    uint32_t feasible;         /* 1 when both floors are met */
} vj_plan_result;

typedef struct vj_load_options {
    uint32_t size;
    const vj_plan_result *plan; /* NULL = planner default for this card */
    const char *vjscore_path;   /* optional .vjscore from `vegajet score` */
    uint32_t flags;
} vj_load_options;

/* ---------------------------------------------------------------- generate */
typedef struct vj_token {
    const char *text;          /* UTF-8 piece, valid for the callback only */
    size_t length;
    int32_t token_id;
    float logprob;             /* log p(token); 0 when logprobs were not requested */
} vj_token;

/* Return 0 to continue, non-zero to cancel generation. */
typedef int (*vj_token_callback)(void *user_data, const vj_token *token);

typedef struct vj_generate_request {
    uint32_t size;             /* sizeof(vj_generate_request) */
    const char *prompt;        /* required, UTF-8, not owned */
    uint32_t max_tokens;
    float temperature;         /* 0 = greedy */
    float top_p;
    int32_t top_k;             /* 0 = disabled */
    float repeat_penalty;      /* 1 = disabled */
    uint64_t seed;
    uint32_t flags;            /* bit 0: request logprobs */
} vj_generate_request;

typedef struct vj_generate_stats {
    uint32_t size;             /* set by the caller before vj_generate() */
    uint32_t prompt_tokens;
    uint32_t completion_tokens;
    double prefill_ms;
    double decode_ms;
    int32_t finish_reason;     /* 0 stop, 1 length, 2 cancelled, 3 error */
} vj_generate_stats;

/* ---------------------------------------------------------------- lifecycle */
vj_status vj_open(const vj_open_options *options, vj_handle **out_handle);
vj_status vj_plan(vj_handle *handle, const vj_plan_request *request, vj_plan_result *out_result);
vj_status vj_load(vj_handle *handle, const vj_load_options *options);
vj_status vj_generate(vj_handle *handle, const vj_generate_request *request, vj_token_callback callback,
                      void *user_data, vj_generate_stats *out_stats);
vj_status vj_kv_reset(vj_handle *handle);
vj_status vj_kv_save(vj_handle *handle, const char *path);
vj_status vj_kv_load(vj_handle *handle, const char *path);
vj_status vj_cancel(vj_handle *handle);
void vj_close(vj_handle *handle);

/* ---------------------------------------------------------------- helpers */
const char *vj_last_error(const vj_handle *handle); /* valid until the next call on this handle */
const char *vj_version(void);
void vj_string_free(char *value); /* frees strings returned by the library */

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* VEGAJET_C_API_H */
