"""Import only OMP's Mistral browser-login key; never print credential material."""
import hmac
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    if os.getuid() != Path('$HOME').stat().st_uid:
        raise RuntimeError('Run as user, without sudo')
    result = subprocess.run(['omp', 'auth', 'export'], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError('OMP export failed')
    export = json.loads(result.stdout)
    matches = [row['credential'] for row in export.get('credentials', [])
               if row.get('provider') == 'mistral'
               and row.get('credential', {}).get('type') == 'api_key'
               and row['credential'].get('source') == 'login']
    if len(matches) != 1 or not isinstance(matches[0].get('key'), str) or not matches[0]['key'].strip():
        raise RuntimeError('Expected exactly one Mistral browser-login API key')
    key = matches[0]['key']
    sys.path.insert(0, '$HOME/.hermes/hermes-agent')
    import hermes_bootstrap
    from gateway.run import _profile_runtime_scope
    from hermes_cli.auth import _auth_file_path, _auth_store_lock, _load_auth_store, _save_auth_store
    from agent.credential_pool import PooledCredential

    root = Path('$HOME/.hermes')
    homes = [root, *sorted(p.parent for p in (root / 'profiles').glob('*/config.yaml'))]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    provider = 'mistral-api'
    row = PooledCredential(provider=provider, id='omp-mistral-login',
        label='OMP Mistral browser login', auth_type='api_key', priority=0,
        source='manual:omp-login', access_token=key,
        base_url='https://api.mistral.ai/v1').to_dict()
    for home in homes:
        with _profile_runtime_scope(home):
            target = home / 'auth.json'
            if _auth_file_path().resolve() != target.resolve():
                raise RuntimeError('Profile auth target mismatch')
            with _auth_store_lock():
                store = _load_auth_store()
                pool = store.setdefault('credential_pool', {})
                if not isinstance(pool, dict):
                    raise RuntimeError('Invalid credential pool')
                existing = pool.get(provider, [])
                if not isinstance(existing, list):
                    raise RuntimeError('Invalid provider pool')
                backup = target.with_name(f'{target.name}.{stamp}.bak')
                if backup.exists():
                    raise RuntimeError('Backup collision')
                shutil.copy2(target, backup)
                pool[provider] = [entry for entry in existing if entry.get('id') != row['id']] + [row]
                _save_auth_store(store, target_path=target)
                verified = _load_auth_store().get('credential_pool', {}).get(provider, [])
                saved = [entry for entry in verified if entry.get('id') == row['id']]
                if len(saved) != 1 or not hmac.compare_digest(saved[0].get('access_token', ''), key):
                    raise RuntimeError('Credential readback mismatch')
                if target.stat().st_uid != os.getuid() or target.stat().st_mode & 0o777 != 0o600:
                    raise RuntimeError('Unexpected auth ownership or mode')
            print(f'{home.name}: exact OMP login key stored and verified; backup {backup.name}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Never serialize exception arguments, subprocess output, or credential dictionaries.
        print(f'Import stopped ({type(exc).__name__}); no credential values displayed.', file=sys.stderr)
        raise SystemExit(1)
