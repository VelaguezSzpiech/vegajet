#!/usr/bin/env python3
"""Commit the VegaJet tools, notes and run scripts to local Git. Nothing is pushed.

save.py            commit what changed
save.py --list     show what would be added, commit nothing
save.py --project hy41-flash   restrict actions to that repository
Engine source is not touched: it has its own repositories, which are skipped here.
"""
import argparse
import os, subprocess
from pathlib import Path
P = Path('/srv/dev/projects')
REAL_HOME = Path(__import__('os').path.expandvars('$HOME')) if Path(__import__('os').path.expandvars('$HOME/.agents')).is_dir() else Path.home()
WHOLE = [P/'irongate', P/'gpuq-web', P/'gpuq-coordinator', P/'gpuq-batch', P/'gpuq-hyper', P/'gpuq-noreset', P/'gpu-broker',
         P/'mi50-diagnostics', P/'agent-reboot', P/'vegajet-audit-20261228', P/'vegajet-ops', REAL_HOME/'.agents']
NOTES = [P/'hy41-flash', P/'qwen4-race', P/'ds41-iq1m']           # large work folders: notes, scripts and result tables only
KEEP = {'.md', '.py', '.sh', '.tsv', '.csv', '.txt', '.json', '.cpp', '.hpp', '.hip', '.hiph', '.inc', '.patch', '.service', '.path', '.timer', '.rules',
        '.html', '.js', '.css', '.conf', '.toml', '.yaml', '.yml', '.pp_table', '.c', '.h', '.cmake', '.out', ''}
SKIP_DIR = {'.git', '__pycache__', '.venv', 'node_modules', 'build', 'dumps', 'cards', 'cache', 'logs'}
LIMIT = {'whole': 5 << 20, 'notes': 1 << 20}
SECRET = r'''sk-[A-Za-z0-9_-]{24,}|gh[pous]_[A-Za-z0-9]{30,}|BEGIN [A-Z ]*PRIVATE KEY|(api[_-]?key|secret|password|token)['' ]*[:=]['' ]*[A-Za-z0-9_-]{32,}'''
NOTE_EXT = ('.md', '.py', '.sh', '.tsv', '.patch')
def files(root, kind):
    out = []
    for d, dirs, names in os.walk(root):
        depth = len(Path(d).relative_to(root).parts)
        dirs[:] = [] if kind == 'notes' and depth >= 3 else sorted(x for x in dirs if x not in SKIP_DIR and not os.path.exists(f'{d}/{x}/.git') and not os.path.islink(f'{d}/{x}'))
        for n in names:
            f = f'{d}/{n}'
            if os.path.islink(f) or n.endswith('.cmd') or n.startswith('.') and n != '.gitignore': continue
            if kind == 'notes' and not n.endswith(NOTE_EXT): continue
            if kind == 'whole' and Path(n).suffix.lower() not in KEEP and '.bak' not in n: continue
            if os.path.getsize(f) <= LIMIT[kind]: out.append(os.path.relpath(f, root))
    def grep(*a):   # names of the files that match, asked in one go
        r = subprocess.run(['xargs', '-0', '-r', '/usr/bin/grep', *a, '--'], input='\0'.join(out), cwd=root, capture_output=True, text=True, env={**os.environ, 'LC_ALL': 'C'})
        return set(r.stdout.splitlines())
    secret = grep('-lIiE', SECRET); text = grep('-lI', '') if kind == 'whole' else set(out)
    for f in sorted(secret): print('  left out, looks like a secret:', root/f)
    return sorted(f for f in out if f not in secret and (f in text or f.endswith('.pp_table') or not os.path.getsize(root/f)))

WHO = ['-c', 'user.name=VegaJet Coordinator', '-c', 'user.email=vegajet@localhost']      # no author is set on this PC; a local name only
def git(root, *a, **k): return subprocess.run(['git', *WHO, '-C', str(root), *a], check=True, capture_output=True, text=True, **k).stdout

def main(argv=None):
    roots = [(r, 'whole') for r in WHOLE] + [(r, 'notes') for r in NOTES]
    parser = argparse.ArgumentParser(prog='vj save', allow_abbrev=False,
        description='Save local VegaJet tools and notes to Git. No remote pushes.')
    parser.add_argument('--list', action='store_true', help='list file counts without writing to Git')
    parser.add_argument('--project', choices=[r.name for r, kind in roots],
                        help='restrict the save or listing to one registered repository')
    args = parser.parse_args(argv)
    for root, kind in roots:
        if args.project is not None and root.name != args.project:
            continue
        root = root.resolve()
        if not root.is_dir(): print('missing', root); continue
        fs = list(files(root, kind)); size = sum((root/f).stat().st_size for f in fs)
        print(f'{root}: {len(fs)} files, {size/1e6:.1f} MB')
        if args.list: continue
        if not (root/'.git').exists():
            git(root, 'init', '-q', '-b', 'main')
            (root/'.git/info/exclude').write_text('# save.py picks the files, everything else is ignored\n*\n')
        git(root, 'add', '-u')
        if fs: git(root, 'add', '-f', '--pathspec-from-file=-', '--pathspec-file-nul', input='\0'.join(f':(literal){f}' for f in fs))
        if git(root, 'status', '--porcelain', '-uno').strip():
            message = 'Save tools, notes and run scripts'
            if args.project is None:
                message += '\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>'
            git(root, 'commit', '-q', '-m', message)
            print('  committed', git(root, 'rev-parse', '--short', 'HEAD').strip())


if __name__ == '__main__':
    main()
