# SPDX-License-Identifier: AGPL-3.0-only
"""Isolated HY41 serializer delta. Never change a deployed parser in place."""
from hashlib import sha256
from pathlib import Path
from types import ModuleType

BASE='94a90d3c2d2e116fc8c1b55b82fea9e2225b0a23a16fc4d8a72a119ca819d644'
HARDENED='420be5379259db5c1dfd0469484cdaf064bda8a6d0e786f4e958e3d7c1581a55'
_OLD="""        if not -float('inf') < value < float('inf'):
            raise ValueError('nonfinite JSON value')
        return value
"""
_NEW="""        if not -float('inf') < value < float('inf'):
            raise ValueError('nonfinite JSON value')
        # The published JSON uses the shortest round-tripping representation.
        # Compare *decimal values* before schema checks so that, for example,
        # 0.1 is allowed but 1e-400 and 2.0000000000000001 cannot become integers.
        from decimal import Decimal, InvalidOperation
        try:
            if Decimal(text) != Decimal(repr(value)):
                raise ValueError('lossy JSON number')
        except InvalidOperation as exc:
            raise ValueError('invalid JSON exponent') from exc
        return value
"""


def hardened(source):
    raw=Path(source).read_bytes()
    if sha256(raw).hexdigest()!=BASE or raw.count(_OLD.encode())!=1:
        raise ValueError('unknown HY41 text implementation')
    result=raw.replace(_OLD.encode(),_NEW.encode())
    if sha256(result).hexdigest()!=HARDENED:
        raise ValueError('unknown HY41 numeric delta')
    return result


def load(source):
    """Use only the original source plus this delta or its identical sealed form."""
    source=Path(source)
    raw=hardened(Path(__file__).resolve().parents[2]/'hy41_text.py')
    supplied=source.read_bytes()
    if sha256(supplied).hexdigest()!=BASE and raw!=supplied:
        raise ValueError('unknown serializer release')
    module=ModuleType('_hy41_checked_text')
    module.__file__=str(source)
    exec(compile(raw,str(source),'exec'),module.__dict__)
    return module
