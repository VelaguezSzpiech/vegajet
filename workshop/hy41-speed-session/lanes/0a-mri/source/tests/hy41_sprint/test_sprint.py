import os
from pathlib import Path
import subprocess
import sys
import pytest
import sprint as s


@pytest.mark.gpu
@pytest.mark.certify
def test_live(request):
    s.submit(Path(request.config.getoption('--candidate-manifest')))


@pytest.mark.offline
@pytest.mark.parametrize('bad', ['missing', 'warm', 'hot', 'junction', 'ras', 'de', 'ue', 'swap', 'ram', 'vram', 'sensor', None])
def test_sensors(bad):
    cards = [dict(id=i, memory=43, junction=56) for i in range(3)]
    ras = {(i, b, 'ue'): 0 for i in range(3) for b in ('umc', 'gfx', 'mmhub', 'sdma')}
    ras.update({(i, 'umc', 'de'): 0 for i in range(3)})
    if bad == 'missing':
        cards.pop()
    if bad == 'ras':
        del ras[0, 'umc', 'de']
    if bad in ('ue', 'de'):
        ras[1, 'umc', bad] = 1
    if bad in ('warm', 'hot', 'sensor'):
        cards[-1]['memory'] = {'warm': 57, 'hot': 72, 'sensor': None}[bad]
    if bad == 'junction':
        cards[1]['junction'] = 80
    args = (cards, [20, 20, 30925 if bad == 'vram' else 20], ras, 0 if bad == 'ram' else 32 << 20,
            int(bad == 'swap'), bad not in ('vram', 'hot'))
    if bad:
        with pytest.raises((RuntimeError, TypeError)):
            s.validate(*args)
    else:
        s.validate(*args)


@pytest.mark.offline
@pytest.mark.parametrize('status', [{}, {'mode': 'closed'}, {'mode': 'managed', 'jobs': [1], 'queue_clear_cards': [0, 1, 2]}])
def test_queue(status):
    with pytest.raises(RuntimeError):
        s.check_queue(status)


@pytest.mark.offline
def test_swap_exit_race():
    with pytest.raises(RuntimeError, match='missing VmSwap'):
        s.swap_kib(os.getpid(), 'State:\tR (running)\n')
    assert s.swap_kib(os.getpid(), 'VmSwap:\t7 kB\n') == 7
    with subprocess.Popen([sys.executable, '-B', '-c', 'pass']) as child:
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        assert s.swap_kib(child.pid, 'State:\tR (running)\n') is None
        assert s.tree_swap(child.pid) == 0
    assert s.swap_kib(child.pid, '') is None


@pytest.mark.offline
def test_preflight(monkeypatch, tmp_path):
    monkeypatch.setattr(s, 'ADMIT', tmp_path / 'ADMIT')
    monkeypatch.setattr(s, 'WORK', tmp_path)
    monkeypatch.setattr(s, 'SPRINT', tmp_path)
    monkeypatch.setattr(s, 'ROOT', tmp_path)
    env = {'DEV_BULK': str(tmp_path)}
    for key in ('GPUQ_CARDS', 'GPUQ_JOB_ID', 'PYTEST_XDIST_WORKER'):
        with pytest.raises(RuntimeError, match='nested'):
            s.preflight(None, {key: '1'}, 0)
    with pytest.raises(RuntimeError, match='ADMIT'):
        s.preflight(None, env, 0)
    s.ADMIT.write_text('ok')
    with pytest.raises(FileNotFoundError):
        s.preflight(tmp_path / 'missing', env, 0)
    monkeypatch.setattr(s, 'bundle', lambda _: ({'case': 'short'}, tmp_path))
    with pytest.raises(RuntimeError, match='cutoff'):
        s.preflight(None, env, s.CUTOFF - 239)
    with pytest.raises(RuntimeError, match='guard'):
        s.preflight(None, env, 0)


@pytest.mark.offline
@pytest.mark.parametrize('marker,flags,reason', [('gpu', [], '--hy41-live'), ('certify', ['--hy41-live'], '--candidate-manifest')])
def test_refusal(marker, flags, reason):
    proc = subprocess.run([sys.executable, '-B', '-m', 'pytest', '-p', 'no:cacheprovider', '-m', marker,
                           __file__, *flags], capture_output=True, text=True,
                          env=dict(os.environ, PYTEST_ADDOPTS='', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'))
    assert proc.returncode == 4 and reason in proc.stderr, proc
