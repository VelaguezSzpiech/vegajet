#!/usr/bin/python3
"""Check workstation harness bindings. With --apply, add missing links and refresh managed text."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
import time
import yaml

root = Path(__file__).resolve().parent
home = root.parent
rules = root / 'AGENTS.md'
skills = root / 'skills'
catalog = sorted(p.parent for p in skills.glob('*/SKILL.md'))
shared = rules.read_text()
decisions = shared[shared.index('## Local worker decisions'):shared.index('## Local Nano subagents')].strip()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--apply', action='store_true')
apply = parser.parse_args().apply
backup = home / '.local/state/harness-sync' / str(time.time_ns())
changes, conflicts = [], []
profiles = []

def conflict(path):
    conflicts.append(path)
    print('Preserving conflicting file', path)

def link(path, target):
    if not target.exists():
        return conflict(target)
    if path.exists() and path.samefile(target):
        return
    if path.is_symlink() or path.exists():
        return conflict(path)
    changes.append(path)
    if apply:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)

def update(path, old, new):
    if old == new:
        return
    if path.is_symlink():
        return conflict(path)
    changes.append(path)
    print('Update', path)
    if not apply:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o600
    if path.exists():
        if path.read_text() != old:
            return conflict(path)
        dest = backup / path.relative_to(home)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        mode = path.stat().st_mode & 0o777
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as f:
        f.write(new)
    os.chmod(f.name, mode)
    os.replace(f.name, path)

def instructions(path):
    old = path.read_text()
    new = old
    for name in ('storage', 'gpuq', 'worker-policy'):
        start, end = [f'<!-- workstation-{name}:{tag} -->' for tag in ('begin','end')]
        if name == 'worker-policy':
            block = (f'{start}\n{decisions}\n\nRead {rules} for workstation rules. '
                     f'For local work use {skills}/local-swarm/SKILL.md and the relevant engine guide.\n{end}')
        else:
            block = shared[shared.index(start):shared.index(end)+len(end)]
        if start in new or end in new:
            if new.count(start)!=1 or new.count(end)!=1 or new.index(start)>new.index(end):
                return conflict(path)
            new = new[:new.index(start)] + block + new[new.index(end)+len(end):]
        elif name == 'worker-policy':
            new = new.rstrip() + '\n\n' + block + '\n'
    update(path, old, new)

def hermes(folder):
    profiles.append(folder)
    path = folder / 'config.yaml'
    old = path.read_text() if path.exists() else ''
    config = yaml.safe_load(old) or {}
    dirs = config.setdefault('skills', {}).setdefault('external_dirs', [])
    if str(skills) not in dirs:
        if dirs or 'external_dirs:' in old or (old and old.count('\nskills:\n') != 1):
            conflict(path)
        else:
            new = (old or 'skills:\n').replace('skills:\n', f'skills:\n  external_dirs:\n    - {skills}\n', 1)
            dirs.append(str(skills))
            if yaml.safe_load(new) != config:
                raise ValueError(path)
            update(path, old, new)
    for md in (folder/'skills').rglob('SKILL.md'):
        if (skills/md.parent.name/'SKILL.md').exists():
            conflict(md)
    instructions(folder/'SOUL.md')

def harness(folder, filename):
    profiles.append(folder)
    path = folder / filename
    if filename == 'CLAUDE.md':
        if not path.exists():
            update(path, '', f'@{rules}\n')
        elif f'@{rules}' not in path.read_text().splitlines():
            conflict(path)
    elif folder.name == 'agent' and folder.parent.name == '.omp':
        instructions(path)
    else:
        link(path, rules)
    dest = folder / 'skills'
    if dest.is_symlink():
        link(dest, skills)
    else:
        for entry in catalog:
            link(dest / entry.name, entry)

def main():
    if not catalog:
        raise ValueError('Missing skills')
    os.umask(0o077)
    link(home/'.local/bin/sync-harnesses', Path(__file__).resolve())
    for base in [home, *sorted(home.glob('.agui/agui*/home'))]:
        if base != home:
            link(base/'.agents/AGENTS.md', rules)
            link(base/'.agents/skills', skills)
            for cmd in ('swarm swarm-router swarm-delegate nano-loop nano-delegate qwen4-delegate '
                        'hy41-delegate ds41-delegate vibe nano-vibe-fast nano-vibe-fast-turbo nano-vibe-worker '
                        'pi-nano pi-swarm pi-hy41 pi-ds41 vj sync-harnesses').split():
                target = Path(__file__).resolve() if cmd == 'sync-harnesses' else home/'.local/bin'/cmd
                link(base/'.local/bin'/cmd, target)
        for name in ('.codex .codex2 .claude .dsh .gemini .gemini/config .config/opencode '
                     '.pi/agent .prime/agent .vibe .omp/agent .copilot').split():
            folder = base/name
            if folder.is_dir():
                filename = {'.claude':'CLAUDE.md','.gemini':'GEMINI.md',
                            '.copilot':'copilot-instructions.md'}.get(name,'AGENTS.md')
                harness(folder, filename)
        h = base/'.hermes'
        for folder in [h,*sorted(h.glob('profiles/*'))]:
            if (folder/'SOUL.md').is_file():
                hermes(folder)
    print(len(profiles),'profiles,',len(catalog),'skills,',len(changes),'changes,',len(conflicts),'conflicts')
    if backup.exists():
        print('Backup',backup)
    return int(bool(conflicts or (changes and not apply)))

if __name__ == '__main__':
    raise SystemExit(main())
