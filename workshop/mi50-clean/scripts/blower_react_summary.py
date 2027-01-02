#!/usr/bin/env python3
"""Summarize logs/blower_react_20261126.csv by phase: blower duty/RPM range vs per-card max HBM/junction."""
import csv
rows = list(csv.DictReader(open('$MNT/coding/projects/mi50-clean/logs/blower_react_20261126.csv')))
phases = {}
for r in rows:
    phases.setdefault(r['phase'], []).append(r)
for k, v in phases.items():
    pw = [int(x['pwm4']) for x in v]
    rpm = [int(x['fan4']) for x in v]
    hbm = {b: max(int(x['h' + b]) for x in v) for b in ('0c', '45', '48')}
    jct = {b: max(int(x['j' + b]) for x in v) for b in ('0c', '45', '48')}
    print(f"{k:8s} n={len(v):3d} pwm4 {min(pw)}->{max(pw)} ({min(pw)*100//255}%->{max(pw)*100//255}%) "
          f"rpm {min(rpm)}->{max(rpm)} | max HBM {hbm} | max junction {jct}")
