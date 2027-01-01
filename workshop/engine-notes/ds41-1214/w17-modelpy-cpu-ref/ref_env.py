"""Shared loader: injects kernel_cpu as `kernel`, then imports the UNMODIFIED reference model.py.

Only PIL is stubbed (not installed in the ref venv; image_processor.py imports it at module level and
model.py imports image_processor). No GPU, no tilelang. Nothing is written into the reference tree.
"""
import importlib.util
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
REF_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214/inference"
CKPT_DIR = "$MNT/e/models-test/deepseek-v4.1-flash-1214"
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _stub_pil():
    try:
        import PIL.Image  # noqa: F401
        return False
    except ImportError:
        pass
    pil = types.ModuleType("PIL")
    for n in ("Image", "ImageOps"):
        sub = types.ModuleType("PIL." + n)
        setattr(pil, n, sub)
        sys.modules["PIL." + n] = sub
    sys.modules["PIL"] = pil
    return True


def load_model(module_name="ds41_model_ref"):
    """Return the reference model.py module, executed against kernel_cpu."""
    import kernel_cpu

    sys.modules["kernel"] = kernel_cpu
    _stub_pil()
    if REF_DIR not in sys.path:
        sys.path.append(REF_DIR)  # for engram / image_processor / vision (real, unmodified)
    spec = importlib.util.spec_from_file_location(module_name, os.path.join(REF_DIR, "model.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = m
    spec.loader.exec_module(m)
    assert m.act_quant is kernel_cpu.act_quant and m.sparse_attn is kernel_cpu.sparse_attn
    return m
