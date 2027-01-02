"""Enumeration only. Run under the installed broker and the project queue."""
import ctypes as c
from pathlib import Path
import os
import subprocess as sp

sp.run(['/usr/local/bin/gpuq','verify'],check=True,stdout=sp.DEVNULL)
physical = os.environ['GPUQ_CARDS']
assert physical==os.environ['VJ_GPU_DEVICES']==os.environ['VEGAJET_CARD_MASK']
devices = sorted(p.resolve().name for p in Path('/sys/class/drm').glob('renderD*/device') if (p/'vendor').read_text().strip()=='0x1002')
expected = [devices[int(i)] for i in physical.split(',')]
lib = c.CDLL('/opt/rocm/lib/libamdhip64.so')
n = c.c_int()
assert lib.hipGetDeviceCount(c.byref(n))==0
actual = []
for ordinal in range(n.value):
    bus = c.create_string_buffer(64)
    assert lib.hipDeviceGetPCIBusId(bus,64,ordinal)==0
    actual.append(bus.value.decode().lower())
print('physical',physical,'HIP',os.environ['HIP_VISIBLE_DEVICES'],'actual',actual,flush=True)
assert actual==expected,(actual,expected)
