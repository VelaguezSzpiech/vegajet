"""Minimal Windows HIP probe: can a HIP runtime DLL see and use the MI50?
  python hip_probe.py [path\\to\\amdhip64*.dll]   (default: the driver's System32 amdhip64.dll)
"""
import ctypes
import os
import sys

dll = sys.argv[1] if len(sys.argv) > 1 else r"C:\Windows\System32\amdhip64.dll"
os.add_dll_directory(os.path.dirname(dll))
hip = ctypes.CDLL(dll)
ver = ctypes.c_int()
print("hipRuntimeGetVersion rc", hip.hipRuntimeGetVersion(ctypes.byref(ver)), "version", ver.value)
n = ctypes.c_int()
print("hipGetDeviceCount rc", hip.hipGetDeviceCount(ctypes.byref(n)), "count", n.value)
for i in range(n.value):
    name = ctypes.create_string_buffer(256)
    hip.hipDeviceGetName(name, 256, i)
    arch = ctypes.create_string_buffer(256)
    # hipDeviceAttributeGcnArchName is not exposed via attribute API; use the props struct's name field instead
    total = ctypes.c_size_t()
    hip.hipDeviceTotalMem(ctypes.byref(total), i)
    print(f"device {i}: {name.value.decode(errors='replace')} {total.value / 2**30:.1f} GiB")
    hip.hipSetDevice(i)
    p = ctypes.c_void_p()
    rc = hip.hipMalloc(ctypes.byref(p), ctypes.c_size_t(64 << 20))
    print(f"  hipMalloc 64 MiB rc {rc}")
    if rc == 0:
        print("  hipFree rc", hip.hipFree(p))
