"""Exercise capture parsing and thermal boundaries without opening any GPU device."""
import importlib.util
from pathlib import Path
import struct
import subprocess
import tempfile
from unittest import mock

root = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('watch', root / 'watch.py')
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)

def expect_failure(func, *args):
    try:
        func(*args)
    except RuntimeError:
        return
    raise AssertionError('unsafe condition accepted')

def guards():
    lease = dict(cards=[0], power_cap=175, mclk_mhz=1140)
    watch.verify_lease(lease)
    for k, v in [('cards', [1]), ('cards', [0,1]), ('power_cap',176), ('mclk_mhz',1139)]:
        expect_failure(watch.verify_lease, {**lease,k:v})
    for j,m,v in [(87,70,30.2),(88,69,2),(77,71,2),(60,42,30.201)]:
        peak = [0,0,0]
        with mock.patch.object(watch.monitor, 'telemetry', return_value={'0c':[j,m]}), \
             mock.patch.object(watch.monitor, 'read', return_value=str(int(v*2**30))):
            if j<88 and m<71 and v<=30.2:
                watch.sample(peak)
                assert peak[:2]==[j,m]
            else:
                expect_failure(watch.sample,peak)
    print('PASS lease, temperature and VRAM boundary checks')

def synthetic(nh):
    # Reversed lane order checks that subsetting follows lane identifiers.
    ctx = 250880
    lane_order = list(reversed(range(10)))
    pos = [(lane<<20) + 250000 + offset for lane in lane_order for offset in range(3)]
    run = [(3<<8)+3*i for i in range(10)]
    raw = bytearray(struct.pack('<44I',30,10,ctx,*pos,*run,nh))
    raw += (bytes(range(256))+struct.pack('<ff',.1,.2))*(nh*30)
    raw += struct.pack('<2048I',*range(200000,202048))*30
    for i in range(30):
        raw += struct.pack('<f',i-.25)*(16*nh*256)
    raw += struct.pack('<ff',-3.5,124.5)*(30*16*nh)
    raw += struct.pack('<I',10*2048)
    for lane in range(10):
        row = bytes([lane+1])*384+struct.pack('<4f',.1,.2,.3,.4)
        for i in range(200000,202048):
            raw += struct.pack('<I',lane*ctx+i)+row
    return raw

def run(a,b):
    return subprocess.run([root/'bench','--cpu',a,b],capture_output=True,text=True)

def fixtures():
    with tempfile.TemporaryDirectory(dir=root) as temp:
        a,b = Path(temp)/'a',Path(temp)/'b'
        data = synthetic(6)
        a.write_bytes(data)
        b.write_bytes(synthetic(5))
        ok = run(a,b)
        assert ok.returncode==0 and ok.stdout.count('CPU layout PASS')==8,ok
        print('PASS all eight synthetic layouts and sparse image reconstruction')
        sel=176+30*6*264
        part=sel+30*2048*4
        stats=part+30*16*6*256*4
        count=stats+30*16*6*2*4
        edits=[(8,250879,'lane header'),(132,0,'run descriptor'),(172,5,'wrong rank'),
               (176+256,0x7f800000,'query scale'),(sel,250001,'noncausal'),
               (part,0x7fc00000,'reference partial'),(stats+4,0,'reference stat'),
               (count,20479,'count mismatch'),(count+408,200000,'duplicate'),
               (count+8+384,0x7f800000,'KV scale')]
        for offset,value,reason in edits:
            with a.open('r+b') as f:
                f.seek(offset)
                f.write(struct.pack('<I',value))
            res=run(a,b)
            assert res.returncode and reason in res.stderr,(reason,res)
            with a.open('r+b') as f:
                f.seek(offset)
                f.write(data[offset:offset+4])
        with a.open('ab') as f:
            f.write(b'X')
        assert 'trailing data' in run(a,b).stderr
        with a.open('r+b') as f:
            f.truncate(len(data)-1)
        assert 'short KV' in run(a,b).stderr
        print('PASS 12 malformed captures rejected before any device setup')

def reports():
    spec = importlib.util.spec_from_file_location('report', root / 'report.py')
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        path = Path(temp)/'synthetic.log'
        lines = ['MODULE trial=0','MODULE trial=1']
        for nh in [5,6]:
            for m in [14,15,20,30]:
                key = f'nh={nh} M={m} trial=1'
                for n in range(36):
                    order = 'BA' if n % 2 else 'AB'
                    lines.append(f'PAIR {key} n={n} order={order} base_us={200+n} trial_us={130+n}')
                lines.append(f'PASS {key} pairs=36 base_us=217.5 trial_us=147.5 save_us=70 p10=70 p90=70 checked={74*m*16*nh*258*4}')
        lines.extend(['heat pause_ms=0.0 peak_j=75.0','cards released in 20 ms, 0 errors','peak j/hbm/GiB [75,64,3.8]'])
        valid='\n'.join(lines)
        path.write_text(valid)
        with mock.patch('builtins.print'):
            assert len(report.read(path)) == 8
        for a,b in [('order=AB','order=BA'),('pairs=36','pairs=35'),('0 errors','1 errors'),('pause_ms=0.0','pause_ms=1.0'),('save_us=70','save_us=80')]:
            path.write_text(valid.replace(a,b,1))
            try:
                report.read(path)
            except ValueError:
                continue
            raise AssertionError('unsafe report accepted')
    print('PASS synthetic timing summary and five negative cases')

guards()
fixtures()
reports()

