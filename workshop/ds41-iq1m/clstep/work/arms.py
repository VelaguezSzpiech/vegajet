#!/usr/bin/python3 -B
# arms.py: run several arms one after another inside one card grant. ARMS="A=1 B=2;A=0" (';' separates arms), ARM_BIN = engine.
# SIGINT/SIGTERM from guarded.py (heat stop, end of lease) is passed on to the running engine and no further arm starts.
import os, signal, subprocess, sys, time
child = None; stop = 0
def on(sig, _):
    global stop
    stop = sig
    if child and child.poll() is None: child.send_signal(sig)
signal.signal(signal.SIGINT, on); signal.signal(signal.SIGTERM, on)
here = os.path.dirname(os.path.abspath(__file__))
def drained(): # the next engine refuses to start while the last one's card memory is still being freed
    t0 = time.time()
    while time.time() - t0 < 40 and not stop:
        u = [int(open(f'/sys/bus/pci/devices/0000:{b}:00.0/mem_info_vram_used').read()) for b in ('0c', '45', '48')]
        if max(u) < 1 << 29: return
        time.sleep(.5)
def main(binary, arms, argv):
    global child
    for n, a in enumerate(arms):
        if n: drained()
        if stop: return 130
        e = dict(os.environ); kv = dict(x.split('=', 1) for x in a.split()); e.update(kv)
        t = e.get('VJ_STEP_TIMELINE_FILE')
        if t: e['VJ_STEP_TIMELINE_FILE'] = t[:-4] + f'.arm{n}.tsv'
        print('=== ARM', n, a, flush=True); t0 = time.time()
        child = subprocess.Popen([binary] + argv, env=e)
        if stop: child.send_signal(stop)
        while child.poll() is None: time.sleep(.05)
        print(f'=== ARM {n} rc={child.returncode} {time.time()-t0:.0f} s', flush=True)
        if child.returncode: return child.returncode if child.returncode > 0 else 128 - child.returncode
    return 130 if stop else 0
if __name__ == '__main__':
    d = os.path.dirname(os.path.abspath(sys.argv[0]))
    sys.exit(main(os.environ.get('ARM_BIN', d + '/iq_bin'), os.environ.get('ARMS', 'VJ_CODE_VRAM=0;VJ_CODE_VRAM=1').split(';'), sys.argv[1:]))
