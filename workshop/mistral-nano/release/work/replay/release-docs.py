from pathlib import Path
p=Path('$HOME/local-ai/staged/gpuq-thermal-policy/ENGINE-RELEASES.md')
s=p.read_text().replace('80/78','88/78').replace('81/78','88/78').replace('81/72','90/72').replace('82/72','90/72')
s=s.replace("The Hy4.1 and DeepSeek junction pause caps leave one degree below each service's independent stop.", "The Hy4.1 and DeepSeek local shutdown thresholds are 90 °C junction and 72 °C HBM. The 88/71 °C pause defaults leave 2 °C and 1 °C of margin respectively.")
s=s.replace('and `release.py`','`test-guard.py`, `update90.py` and `release90.py`')
s=s.replace("These are user-owned releases independent of the system installer.","The installed thermal releases are `8b0dc9d6-swarm-ablit-thermal` for Qwen4, `bab54646-thermal90` for Hy4.1 and `08c4a71e-thermal90` for DeepSeek. These are user-owned releases independent of the system installer.")
p.write_text(s)
