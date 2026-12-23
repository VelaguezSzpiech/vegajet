# SPDX-License-Identifier: AGPL-3.0-only
"""Run m5n kernels either on the CPU emulator or on a gfx906 card (HIP module API through ctypes).

alloc(array) returns a handle with .addr; read(handle) copies device memory back into a numpy array.
The GPU backend must be started through `gpuq run`; it times each launch with hipDeviceSynchronize.
"""
import ctypes as C
import os
import struct
import subprocess
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "..", "..", "ops", "kernels", "m5n")


def pack_args(*fields):
    """fields: ('P', handle_or_None) | ('Q', int) | ('I', int) | ('f', float); natural C alignment."""
    out = b""
    for kind, v in fields:
        fmt = {"P": "Q", "Q": "Q", "I": "I", "f": "f"}[kind]
        size = struct.calcsize(fmt)
        out += b"\0" * (-len(out) % size)
        if kind == "P":
            v = 0 if v is None else (v if isinstance(v, int) else v.addr)
        out += struct.pack("<" + fmt, v)
    return out + b"\0" * (-len(out) % 8)


class Buf:
    def __init__(self, addr, shape, dtype, host=None):
        self.addr, self.shape, self.dtype, self.host = addr, shape, dtype, host


def _aligned(a):
    raw = np.empty(a.nbytes + 64, np.uint8)
    off = (-raw.ctypes.data) % 64
    view = raw[off:off + a.nbytes].view(a.dtype).reshape(a.shape)
    view[...] = a
    return view


class Emu:
    name = "emu"

    def __init__(self, workdir):
        os.makedirs(workdir, exist_ok=True)
        so = os.path.join(workdir, "libm5n_emu.so")
        subprocess.check_call(["g++", "-O2", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", "-w",
                               "-I", HERE, "-I", KDIR, "-x", "c++", os.path.join(HERE, "emu_lib.cpp"), "-o", so])
        self.lib = C.CDLL(so)

    def alloc(self, a):
        h = _aligned(np.ascontiguousarray(a))
        return Buf(h.ctypes.data, h.shape, h.dtype, h)

    def read(self, b):
        return b.host.copy()

    def launch(self, kernel, args, grid, block):
        g = list(grid) + [1] * (3 - len(grid))
        if self.lib.m5n_emu_launch(kernel.encode(), args, g[0], g[1], g[2], block):
            raise KeyError(kernel)
        return 0.0


class Gpu:
    name = "gpu"

    def __init__(self, hsaco_paths, rocm=os.environ.get("VEGAJET_ROCM_PATH", "/opt/rocm")):
        self.hip = C.CDLL(os.path.join(rocm, "lib", "libamdhip64.so"))
        self.mods = []
        self._chk(self.hip.hipInit(0))
        self._chk(self.hip.hipSetDevice(0))
        for p in hsaco_paths:
            m = C.c_void_p()
            self._chk(self.hip.hipModuleLoad(C.byref(m), p.encode()))
            self.mods.append(m)
        self.fns = {}

    def _chk(self, rc):
        if rc:
            self.hip.hipGetErrorString.restype = C.c_char_p
            raise RuntimeError(f"hip error {rc}: {self.hip.hipGetErrorString(rc)}")

    def _fn(self, name):
        if name not in self.fns:
            for m in self.mods:
                f = C.c_void_p()
                if self.hip.hipModuleGetFunction(C.byref(f), m, name.encode()) == 0:
                    self.fns[name] = f
                    break
            else:
                raise KeyError(name)
        return self.fns[name]

    def alloc(self, a):
        a = np.ascontiguousarray(a)
        p = C.c_void_p()
        self._chk(self.hip.hipMalloc(C.byref(p), C.c_size_t(max(a.nbytes, 4))))
        self._chk(self.hip.hipMemcpy(p, C.c_void_p(a.ctypes.data), C.c_size_t(a.nbytes), 1))
        return Buf(p.value, a.shape, a.dtype)

    def read(self, b):
        out = np.empty(b.shape, b.dtype)
        self._chk(self.hip.hipMemcpy(C.c_void_p(out.ctypes.data), C.c_void_p(b.addr), C.c_size_t(out.nbytes), 2))
        return out

    def launch(self, kernel, args, grid, block, repeat=1):
        f = self._fn(kernel)
        g = list(grid) + [1] * (3 - len(grid))
        blob = C.create_string_buffer(args, len(args))
        # HIP takes one pointer per kernel parameter; every m5n kernel has a single by-value struct.
        params = (C.c_void_p * 1)(C.cast(blob, C.c_void_p))
        best = 1e9
        for _ in range(5 if repeat > 1 else 1):  # min over batches: the card and host are shared
            t0 = time.perf_counter()
            for _ in range(repeat):
                self._chk(self.hip.hipModuleLaunchKernel(f, g[0], g[1], g[2], block, 1, 1, 0, None, params, None))
            self._chk(self.hip.hipDeviceSynchronize())
            best = min(best, (time.perf_counter() - t0) / repeat)
        return best
