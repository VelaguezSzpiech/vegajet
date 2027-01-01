def merge_config(base, overrides):
    """Merge two configuration dictionaries; override values win recursively."""
    result = base.copy()
    for key, value in overrides.items():
        if not value:
            continue
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key].update(value)
        else:
            result[key] = value
    return result
