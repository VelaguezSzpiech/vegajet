"""Call the shared sweeper with Nano post-compilation receipts for every variant."""
import os,sys,importlib.util
from pathlib import Path
assert os.environ['VJ_ALLOW_GPU']=='0'
lab=Path(os.environ['VJ_FAST_LAB'])
spec=importlib.util.spec_from_file_location('autotune',lab/'autotune_hsaco.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.COMPILE_SH=Path(__file__).parent/'compile'
assert '--offline-only' in sys.argv and '--bench-bin' not in sys.argv
assert '--kernarg-map' in sys.argv
sys.exit(m.main())
