cd /srv/dev-bulk/builds/m5n/mtpfast/work/acc
while ! grep -q '^VJ_M5N_RESULT {"id":"[tv][0-9]*_[0-9]","prompt' fin.log 2>/dev/null || pgrep -f 'purpose m5n-mtp-states' >/dev/null; do sleep 4; done
N=8 TH=12 nice -n 10 $HOME/venvs/hfconvert/bin/python -u train.py 1 3e-5 /srv/ai/work/m5n-scratch/t_smoke.pt > smoke.log 2>&1; echo "rc=$?"; tail -8 smoke.log
