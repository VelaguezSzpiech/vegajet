# After the reboot of 2026-12-24 (20:30, approved by the owner: "go do it")
State: main 26c75802 (frozen until the owner's review), branch overnight/staging = same commit (worktree main/work/staging).
Cause: dspark tp3_body (0614c6c6) page fault, card 2 failed its reset. dspark stays off the cards (dspark/work/NO-CARDS) until its CPU bounds proof.
Next steps, in this order:
1. agent-reboot status; gpuq status must say managed; temperatures of all three cards readable. Fan curve still set? (vifte: 30 % at 20-48 C, 60 % at 55, 100 % at 62, hottest junction)
2. rm main/work/overnight/CARDS_DOWN
3. systemctl --user is-active ds41-disk-guard, else: systemd-run --user --collect -q --unit=ds41-disk-guard -p Restart=always -p RestartSec=10 /srv/dev/projects/ds41-iq1m/main/work/overnight/disk-guard.sh
4. background: main/work/overnight/loop.sh (its first pass starts all stopped lanes: Neon 8G, DeepSeek 5G). Must run from the Claude shell, Neon needs its AppArmor profile.
5. background, new log names: main/work/step/run.sh q1 for abc-base-2b / abc-exp-2b (VJ_IQ_SWEEP_M=1 VJ_IQ_SWEEP_REPS=41, base with VJ_FLOW_GU_ROW1=0), q1-x16b (16 VJ_IQ_EXACT=1), q1-x1200b (1200 VJ_IQ_EXACT=1 VJ_IQ_PAUSE_SEC=45), then main/work/cap315.sh (rename its logs), then main/work/overnight/verify.sh (never run in full yet).
