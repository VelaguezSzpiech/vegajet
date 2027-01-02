"""Minimal AMD ADL (atiadlxx.dll) wrapper for the MI50: PMLog sensors + Overdrive8 power limit.

python adl.py probe                 read-only: adapters, sensors, OD8 ranges/current values
python adl.py setpower PERCENT      set OD8 power-limit percentage (negative = below default TDP)
python adl.py resetpower            restore default power limit
"""
import ctypes
import sys

adl = ctypes.CDLL(r"C:\Windows\System32\atiadlxx.dll")

ctypes.cdll.msvcrt.malloc.restype = ctypes.c_void_p
ctypes.cdll.msvcrt.malloc.argtypes = [ctypes.c_size_t]
_MALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)
_malloc = _MALLOC(lambda size: ctypes.cdll.msvcrt.malloc(size))  # ADL frees nothing we keep; small leak is fine

class AdapterInfo(ctypes.Structure):
    _fields_ = [("iSize", ctypes.c_int), ("iAdapterIndex", ctypes.c_int), ("strUDID", ctypes.c_char * 256),
                ("iBusNumber", ctypes.c_int), ("iDeviceNumber", ctypes.c_int), ("iFunctionNumber", ctypes.c_int),
                ("iVendorID", ctypes.c_int), ("strAdapterName", ctypes.c_char * 256),
                ("strDisplayName", ctypes.c_char * 256), ("iPresent", ctypes.c_int), ("iExist", ctypes.c_int),
                ("strDriverPath", ctypes.c_char * 256), ("strDriverPathExt", ctypes.c_char * 256),
                ("strPNPString", ctypes.c_char * 256), ("iOSDisplayIndex", ctypes.c_int)]


class SingleSensor(ctypes.Structure):
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class PMLogDataOutput(ctypes.Structure):
    _fields_ = [("size", ctypes.c_int), ("sensors", SingleSensor * 256)]


class OD8SingleInit(ctypes.Structure):
    _fields_ = [("featureID", ctypes.c_int), ("defaultValue", ctypes.c_int),
                ("minValue", ctypes.c_int), ("maxValue", ctypes.c_int)]


class OD8SingleSet(ctypes.Structure):
    _fields_ = [("value", ctypes.c_int), ("requested", ctypes.c_int), ("reset", ctypes.c_int)]


# ADL_PMLOG_SENSORS (adl_defines.h)
PMLOG = {0: "GFXCLK MHz", 1: "MEMCLK MHz", 2: "SOCCLK MHz", 7: "TEMP_EDGE C", 8: "TEMP_MEM C",
         9: "TEMP_VRVDDC C", 10: "TEMP_VRMVDD C", 13: "FAN_RPM", 14: "FAN_PCT", 16: "SOC_POWER W",
         18: "ACTIVITY_GFX %", 19: "ACTIVITY_MEM %", 20: "GFX_VOLTAGE mV", 22: "ASIC_POWER W",
         26: "TEMP_HOTSPOT C", 27: "TEMP_GFX C", 28: "TEMP_SOC C", 29: "GFX_POWER W", 31: "GFX_CURRENT"}
OD8_POWER_PERCENTAGE = 9
OD8_OPERATING_TEMP_MAX = 13
OD8_NAMES = {0: "GFXCLK_FREQ1", 1: "GFXCLK_FREQ2", 2: "GFXCLK_FREQ3", 3: "GFXCLK_FMIN", 4: "GFXCLK_FMAX",
             5: "GFXCLK_VOLT1", 6: "GFXCLK_VOLT2", 7: "GFXCLK_VOLT3", 8: "UCLK_FMAX", 9: "POWER_PERCENTAGE",
             10: "FAN_MIN_SPEED", 11: "FAN_ACOUSTIC_LIMIT", 12: "FAN_TARGET_TEMP", 13: "OPERATING_TEMP_MAX"}


class ADL:
    def __init__(self):
        self.ctx = ctypes.c_void_p()
        if adl.ADL2_Main_Control_Create(_malloc, 1, ctypes.byref(self.ctx)) != 0:
            raise OSError("ADL2_Main_Control_Create failed")

    def mi50_index(self):
        n = ctypes.c_int()
        adl.ADL2_Adapter_NumberOfAdapters_Get(self.ctx, ctypes.byref(n))
        infos = (AdapterInfo * n.value)()
        for i in infos:
            i.iSize = ctypes.sizeof(AdapterInfo)
        adl.ADL2_Adapter_AdapterInfo_Get(self.ctx, infos, ctypes.sizeof(infos))
        for i in infos:
            if b"DEV_66A1" in i.strPNPString.upper():
                return i.iAdapterIndex, i.strAdapterName.decode(errors="replace")
        raise OSError("MI50 (DEV_66A1) not found via ADL")

    def sensors(self, idx):
        out = PMLogDataOutput()
        out.size = ctypes.sizeof(out)
        rc = adl.ADL2_New_QueryPMLogData_Get(self.ctx, idx, ctypes.byref(out))
        if rc != 0:
            raise OSError(f"ADL2_New_QueryPMLogData_Get rc={rc}")
        return {k: s.value for k, s in enumerate(out.sensors) if s.supported}

    def od8_init(self, idx):
        caps, n = ctypes.c_int(), ctypes.c_int()
        lst = ctypes.POINTER(OD8SingleInit)()
        rc = adl.ADL2_Overdrive8_Init_SettingX2_Get(self.ctx, idx, ctypes.byref(caps), ctypes.byref(n),
                                                    ctypes.byref(lst))
        if rc != 0:
            raise OSError(f"ADL2_Overdrive8_Init_SettingX2_Get rc={rc}")
        return caps.value, [lst[i] for i in range(n.value)]

    def od8_current(self, idx):
        n = ctypes.c_int()
        lst = ctypes.POINTER(ctypes.c_int)()
        rc = adl.ADL2_Overdrive8_Current_SettingX2_Get(self.ctx, idx, ctypes.byref(n), ctypes.byref(lst))
        if rc != 0:
            raise OSError(f"ADL2_Overdrive8_Current_SettingX2_Get rc={rc}")
        return [lst[i] for i in range(n.value)]

    def od8_set(self, idx, feature, value=0, reset=False):
        n = len(self.od8_current(idx))

        class SetSetting(ctypes.Structure):
            _fields_ = [("count", ctypes.c_int), ("table", OD8SingleSet * n)]

        class CurSetting(ctypes.Structure):
            _fields_ = [("count", ctypes.c_int), ("table", ctypes.c_int * n)]

        s, c = SetSetting(), CurSetting()
        s.count = c.count = n
        s.table[feature].value = value
        s.table[feature].requested = 1
        s.table[feature].reset = 1 if reset else 0
        rc = adl.ADL2_Overdrive8_Setting_Set(self.ctx, idx, ctypes.byref(s), ctypes.byref(c))
        if rc != 0:
            raise OSError(f"ADL2_Overdrive8_Setting_Set rc={rc}")
        return c.table[feature]


def probe():
    a = ADL()
    idx, name = a.mi50_index()
    print(f"adapter index {idx}: {name}")
    print("sensors:")
    for k, v in a.sensors(idx).items():
        print(f"  [{k:3}] {PMLOG.get(k, '?'):16} {v}")
    caps, init = a.od8_init(idx)
    cur = a.od8_current(idx)
    print(f"OD8 caps 0x{caps:x}, {len(init)} features:")
    for i, s in enumerate(init):
        if i in OD8_NAMES:
            print(f"  [{i:2}] {OD8_NAMES[i]:20} default {s.defaultValue} min {s.minValue} max {s.maxValue}"
                  f" current {cur[i] if i < len(cur) else '?'}")


def caps():
    a = ADL()
    idx, name = a.mi50_index()
    sup, ena, ver = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    rc = adl.ADL2_Overdrive_Caps(a.ctx, idx, ctypes.byref(sup), ctypes.byref(ena), ctypes.byref(ver))
    print(f"{name}: Overdrive_Caps rc={rc} supported={sup.value} enabled={ena.value} version={ver.value}")
    # OverdriveN temperatures (millidegrees): 1 core/edge, 2 memory, 3 vrm core, 4 vrm mem, 7 hotspot
    for t, label in [(1, "edge"), (2, "mem"), (3, "vrm_core"), (4, "vrm_mem"), (7, "hotspot")]:
        v = ctypes.c_int()
        rc = adl.ADL2_OverdriveN_Temperature_Get(a.ctx, idx, t, ctypes.byref(v))
        print(f"  ODN temp {label:9} rc={rc} value={v.value}")

    class ODNPowerLimit(ctypes.Structure):
        _fields_ = [("iMode", ctypes.c_int), ("iTDPLimit", ctypes.c_int), ("iMaxOperatingTemperature", ctypes.c_int)]

    p = ODNPowerLimit()
    rc = adl.ADL2_OverdriveN_PowerLimit_Get(a.ctx, idx, ctypes.byref(p))
    print(f"  ODN power limit rc={rc} mode={p.iMode} tdp%={p.iTDPLimit} maxtemp={p.iMaxOperatingTemperature}")
    t5 = (ctypes.c_int * 2)(8, 0)  # ADLTemperature {iSize, iTemperature millidegrees}
    rc = adl.ADL2_Overdrive5_Temperature_Get(a.ctx, idx, 0, t5)
    print(f"  OD5 temp rc={rc} value={t5[1]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        probe()
    elif cmd == "caps":
        caps()
    elif cmd in ("setpower", "resetpower"):
        a = ADL()
        idx, _ = a.mi50_index()
        pct = int(sys.argv[2]) if cmd == "setpower" else 0
        got = a.od8_set(idx, OD8_POWER_PERCENTAGE, pct, reset=(cmd == "resetpower"))
        print(f"power percentage now {got}")
    else:
        print(__doc__)
