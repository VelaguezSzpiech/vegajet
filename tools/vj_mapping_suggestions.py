#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Read schema_version 1 expected/observed GGUF metadata from stdin; print review JSON only.

Expected entries: name, required, shapes_ne (alternatives; 0 wildcards), allowed_types
(independent role-specific proof, never inferred from TensorSpec). Observations: name,
shape_ne, ggml_type. This tool neither rewrites a file nor decides model support.
"""
import json
import sys

# ggml-org/llama.cpp 2ce91a907516f72be176f3bd9eb39a578b033060, gguf-py/gguf/tensor_mapping.py
# blob 86f53edfe09e086d1149eb41712eeb36998c2ce3:11-19,3603-3639. Only TOKEN_EMBD + .weight.
ROLE = 'token_embd.weight'
ALIASES = {s + '.weight' for s in ('model.embed_tokens', 'transformer.wte', 'tok_embeddings',
                                    'transformer.word_embeddings')}
BLOCK = {0: 1, 1: 1, 2: 32}  # core/ggml_types.hpp: F32, F16, Q4_0


def matrix(shape, minimum):
    return (isinstance(shape, list) and len(shape) == 2
            and all(type(n) is int and minimum <= n < 2**64 for n in shape))


def compatible(role, tensor):
    allowed, alternatives = role.get('allowed_types'), role.get('shapes_ne')
    ty, actual = tensor.get('ggml_type'), tensor.get('shape_ne')
    if (type(role.get('required')) is not bool or not isinstance(allowed, list)
            or not all(type(t) is int and t in BLOCK for t in allowed)
            or type(ty) is not int or ty not in allowed or not matrix(actual, 1) or actual[0] % BLOCK[ty]
            or not isinstance(alternatives, list) or not all(matrix(s, 0) for s in alternatives)):
        return False
    return sum(all(want == 0 or want == got for want, got in zip(shape, actual))
               for shape in alternatives) == 1


def review(doc):
    if (not isinstance(doc, dict) or type(doc.get('schema_version')) is not int or doc['schema_version'] != 1
            or not all(isinstance(doc.get(k), list) for k in ('expected', 'observed'))):
        raise ValueError('expected schema_version 1 and expected/observed arrays')
    expected, observed = doc['expected'], doc['observed']
    for row in expected + observed:
        if not isinstance(row, dict) or not isinstance(row.get('name'), str) or not row['name']:
            raise ValueError('each entry needs a name')
    roles = [r for r in expected if r['name'] == ROLE]
    sources = [o for o in observed if o['name'] in ALIASES]
    known = {r['name'] for r in expected}
    unresolved = {o['name'] for o in observed if o['name'] not in known}
    suggestions = []
    operations = doc.get('operations', [])
    if not isinstance(operations, list):
        raise ValueError('operations must be an array')
    if (not operations and len(roles) == len(sources) == 1 and sources[0]['name'] not in known
            and not any(o['name'] == ROLE for o in observed) and compatible(roles[0], sources[0])):
        suggestions.append(dict(source=sources[0]['name'], target=ROLE))
        unresolved.remove(sources[0]['name'])
    return dict(review_only=True, suggestions=suggestions, unresolved=sorted(unresolved),
                unsupported_operations=operations)


if __name__ == '__main__':
    try:
        print(json.dumps(review(json.load(sys.stdin)), sort_keys=True))
    except ValueError as exc:
        sys.exit(str(exc))
