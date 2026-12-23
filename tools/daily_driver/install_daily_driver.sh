#!/usr/bin/env bash
# No Pi writes. The default only checks the config and prints the plan.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
exec python3 -IB - "$here/vegajet-ds41" "$@" <<'PY'
import argparse, json, os, shlex, stat, subprocess, sys, tempfile
from pathlib import Path

def need(ok, what):
    if not ok: raise ValueError(what)

def unique(pairs):
    obj = dict(pairs)
    need(len(pairs)==len(obj),'duplicate config key')
    return obj

def main():
    p = argparse.ArgumentParser(prog='install_daily_driver.sh',allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true',help='validate only (default)')
    mode.add_argument('--execute',action='store_true',help='install/update the launcher, never edit Pi config')
    a = p.parse_args(sys.argv[2:])
    src = Path(sys.argv[1])
    dest = Path.home()/'.local/bin/vegajet-ds41'
    cfg = Path.home()/'.pi/agent/models.json'
    need(src.is_file() and not src.is_symlink(), f'missing or linked source: {src}')
    subprocess.run(['bash','-n',str(src)],check=True)
    providers = json.loads(cfg.read_bytes(),object_pairs_hook=unique)['providers']
    provider = providers['vegajet-local']
    need(provider['baseUrl'].rstrip('/')=='http://127.0.0.1:8080/v1', 'expected baseUrl http://127.0.0.1:8080/v1')
    matches = [m for m in provider['models'] if m.get('id')=='ds41']
    need(len(matches)==1 and matches[0].get('contextWindow')==1048576, 'expected exactly one ds41 with contextWindow 1048576')
    need(matches[0].get('api',provider.get('api'))=='openai-completions', 'expected openai-completions API')
    print(f'OK {cfg}: vegajet-local / ds41 / 1048576 / 127.0.0.1:8080 (read-only)')
    need(not dest.is_symlink(), f'refusing symlink: {dest}')
    if dest.exists():
        st = dest.stat()
        need(stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1, f'unsafe destination: {dest}')
    if not a.execute:
        print(f'DRY RUN: would install {src} -> {dest} (0755); rerun with --execute')
    else:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as out:
            tmp = Path(out.name)
            try:
                # Keep the repository-relative helpers available from the installed command.
                launcher = '#!/usr/bin/env bash\nexec bash '+shlex.quote(str(src))+' "$@"\n'
                out.write(launcher.encode()); out.flush()
                os.fchmod(out.fileno(),0o755); os.fsync(out.fileno())
                subprocess.run(['bash','-n',str(tmp)],check=True)
                os.replace(tmp,dest)
            finally: tmp.unlink(missing_ok=True)
        print('Installed:',dest)
    print('Start (approved GUARD exported):',shlex.quote(str(dest)))
    print('Once READY, another terminal: pi --offline --provider vegajet-local --model ds41')

try: main()
except Exception as e:
    print('REFUSE: check launcher and ~/.pi/agent/models.json:',e,file=sys.stderr); sys.exit(2)
PY
