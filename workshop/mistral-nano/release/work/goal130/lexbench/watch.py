"""Card 0 guard for the draft head correctness check. Only run through job inside the reservation."""
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, '$HOME/local-ai/staged/gpuq-thermal-policy')
import monitor

ROOT = Path(__file__).resolve().parent
USED = Path('/sys/bus/pci/devices/<pci-0c>/mem_info_vram_used')

def verify_lease(job):
    if (job['cards'], job['power_cap'], job['mclk_mhz']) != ([0], 175, 1140):
        raise RuntimeError('requires a card 0 lease at 175 W and 1140 MHz MCLK')

def sample(peak):
    j, m = monitor.telemetry(175)['0c']
    v = int(monitor.read(USED)) / (2 ** 30)
    if not (0 < j < 88 and 0 < m < 71 and 0 <= v <= 30.2):
        raise RuntimeError(f'guard triggered at {j} C junction, {m} C HBM, {v} GiB')
    peak[:] = [max(a, b) for a, b in zip(peak, (j, m, v))]

def main(candidates):
    if len(candidates) != 1 or not all(p.is_file() for p in candidates):
        raise ValueError('job path/to/lexical.co')
    verify_lease(monitor.gpuq('verify')['job'])
    monitor.BDFS = ('0c',)
    peak = [0.0, 0.0, 0.0]
    sample(peak)
    child = subprocess.Popen([str(ROOT/'bench'), '--screen', *map(str, candidates)], cwd=ROOT)
    try:
        while child.poll() is None:
            sample(peak)
            time.sleep(.10)
        sample(peak)
        print('Card 0 checks 175W 1140MHz UE=0 DE=0 peak j/hbm/GiB', peak, flush=True)
        return child.returncode
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()

if __name__ == '__main__':
    sys.exit(main([Path(p).resolve() for p in sys.argv[1:]]))

