import copy


def merge_config(base, overrides):
    """Merge two configuration dictionaries; override values win recursively.

    Falsy and None override values are accepted; lists replace instead of
    merging; both inputs are left unchanged and the result shares no
    mutable state with either input.
    """
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result
