"""Read GPU temperature / power / fan via Windows D3DKMT adapter perf data (same source as Task Manager).
Read-only. Usage: python mi50_telemetry.py [--watch SECONDS]
"""
import ctypes
import ctypes.wintypes as wt
import sys
import time

gdi = ctypes.WinDLL("gdi32")


class LUID(ctypes.Structure):
    _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]


class ADAPTERINFO(ctypes.Structure):
    _fields_ = [("hAdapter", ctypes.c_uint), ("AdapterLuid", LUID),
                ("NumOfSources", wt.ULONG), ("bPrecisePresentRegionsPreferred", wt.BOOL)]


class ENUMADAPTERS2(ctypes.Structure):
    _fields_ = [("NumAdapters", wt.ULONG), ("pAdapters", ctypes.POINTER(ADAPTERINFO))]


class QUERYADAPTERINFO(ctypes.Structure):
    _fields_ = [("hAdapter", ctypes.c_uint), ("Type", ctypes.c_int),
                ("pPrivateDriverData", ctypes.c_void_p), ("PrivateDriverDataSize", ctypes.c_uint)]


class REGINFO(ctypes.Structure):
    _fields_ = [("AdapterString", ctypes.c_wchar * 260), ("BiosString", ctypes.c_wchar * 260),
                ("DacType", ctypes.c_wchar * 260), ("ChipType", ctypes.c_wchar * 260)]


class PERFDATA(ctypes.Structure):
    _fields_ = [("PhysicalAdapterIndex", ctypes.c_uint32), ("MemoryFrequency", ctypes.c_uint64),
                ("MaxMemoryFrequency", ctypes.c_uint64), ("MaxMemoryFrequencyOC", ctypes.c_uint64),
                ("MemoryBandwidth", ctypes.c_uint64), ("PCIEBandwidth", ctypes.c_uint64),
                ("FanRPM", ctypes.c_ulong), ("Power", ctypes.c_ulong),
                ("Temperature", ctypes.c_ulong), ("PowerStateOverride", ctypes.c_ubyte)]


KMTQAITYPE_ADAPTERREGISTRYINFO = 8
KMTQAITYPE_ADAPTERPERFDATA = 62


def query(h, typ, buf):
    q = QUERYADAPTERINFO(h, typ, ctypes.cast(ctypes.byref(buf), ctypes.c_void_p), ctypes.sizeof(buf))
    return gdi.D3DKMTQueryAdapterInfo(ctypes.byref(q))


def adapters():
    e = ENUMADAPTERS2(0, None)
    gdi.D3DKMTEnumAdapters2(ctypes.byref(e))
    arr = (ADAPTERINFO * e.NumAdapters)()
    e.pAdapters = arr
    if gdi.D3DKMTEnumAdapters2(ctypes.byref(e)) != 0:
        raise OSError("D3DKMTEnumAdapters2 failed")
    out = []
    for a in arr[: e.NumAdapters]:
        r = REGINFO()
        ok = query(a.hAdapter, KMTQAITYPE_ADAPTERREGISTRYINFO, r) == 0
        # AdapterString is the INF's generic "AMD Radeon(TM) Graphics"; ChipType carries the PCI ID
        name = f"{r.AdapterString} [{r.ChipType}]" if ok else "?"
        out.append((a.hAdapter, name))
    return out


def read(h):
    """Returns (temp_c or None, power_pct or None, fan_rpm) for one adapter handle."""
    p = PERFDATA()
    if query(h, KMTQAITYPE_ADAPTERPERFDATA, p) != 0:
        return None, None, None
    temp = p.Temperature / 10.0 if p.Temperature else None
    power = p.Power / 10.0 if p.Power else None
    return temp, power, p.FanRPM


def mi50_handle():
    for h, name in adapters():
        if "0x66A1" in name:
            return h, name
    return None, None


if __name__ == "__main__":
    watch = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--watch" else 0
    end = time.time() + watch
    while True:
        for h, name in adapters():
            t, pw, fan = read(h)
            print(f"{time.strftime('%H:%M:%S')} | {name} | temp {t} C | power {pw} % | fan {fan} rpm", flush=True)
        if time.time() >= end:
            break
        time.sleep(2)
