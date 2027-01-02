import pathlib
import subprocess
import sys

sys.path.insert(0, "/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n")
import nano

def test_profiles():
    for profile in ("fast", "fast-turbo"):
        m = nano.models(profile, 4, True, 1048576)
        data = m["data"][0]
        assert data["profile"] == profile
        assert data["lanes"] == 4
        assert data["independent"] is True
        assert data["context_length"] == 1048576
        assert data["context_limits"] == {"1": 1048576, "2": 1048576, "3": 524288, "4": 262144}
    print("PASS test_profiles (fast, fast-turbo)")

def test_admission_and_no_shrink_evict():
    # 1x1M
    active = {}
    g = nano.fast_admit(active, 1048000, 4096)
    assert g == 576
    active[1] = 1048000 + g

    # 2x1M
    g2 = nano.fast_admit(active, 1048000, 4096)
    assert g2 == 576
    active[2] = 1048000 + g2

    # Active users not modified; 3rd request refused
    try:
        nano.fast_admit(active, 1000, 100)
        assert False, "expected RuntimeError for 3rd request under 2x1M"
    except RuntimeError:
        pass
    assert active == {1: 1048576, 2: 1048576}

    # 4x250K
    a4 = {}
    for i in range(1, 5):
        gi = nano.fast_admit(a4, 250000, 4096)
        assert gi == 4096
        a4[i] = 254096
    try:
        nano.fast_admit(a4, 100, 10)
        assert False, "expected RuntimeError for 5th user"
    except RuntimeError:
        pass
    assert a4 == {1: 254096, 2: 254096, 3: 254096, 4: 254096}

    # 3x512K admitted, 4x512K refused without shrinking active users
    a3 = {}
    for i in range(1, 4):
        gi = nano.fast_admit(a3, 520000, 4288)
        assert gi == 4288
        a3[i] = 524288
    try:
        nano.fast_admit(a3, 520000, 4288)
        assert False, "expected ValueError for 4th 512K chat"
    except ValueError:
        pass
    assert a3 == {1: 524288, 2: 524288, 3: 524288}
    print("PASS test_admission_and_no_shrink_evict")

def test_nano_fast_script():
    path = "/srv/dev-bulk/builds/m5n/fast/integration/tools/m5n/nano-fast"
    r = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    script = pathlib.Path(path).read_text()
    assert "--preload 8192|249984|1047552" in script
    assert "M5N_FAST_STOP=$3" in script
    assert "nano-fast) profile=fast; bank=q8 ;;" in script
    assert "nano-fast-turbo) profile=fast-turbo; bank=turbo ;;" in script
    print("PASS test_nano_fast_script")

if __name__ == "__main__":
    test_profiles()
    test_admission_and_no_shrink_evict()
    test_nano_fast_script()
