"""One snapshot and one inventory policy for the CLI, sealer and prover."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from types import MappingProxyType
from typing import Mapping

from . import ram_tier
from .schema import (MEASURED_FORMAT, merged_buckets, strict_loads, validate_baseline, validate_hardware,
                     validate_host_profile)

EXIT_SPEC_NOT_FOUND = 2
EXIT_TAMPERED_SPEC = 3
ROLES = {'hw': 'hardware', 'models': 'model', 'baselines': 'baselines', 'plans': 'resident_plan',
         'ram': 'ram_tier'}
# Generated inputs are sealed, but are never selectable as baseline specs.
CATALOGS = {'baselines/' + name + '.json' for name in (
    'lifted_w33_hot_catalog', 'optimal_tiles', 'ALL_DS41_OPPORTUNITIES')}
SCHEMA = 'lifted_math.schema.json'
HOST_SPEC_ID = 'host_cpu_ram_pcie'
SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*')
# Review changes to this trust anchor separately from generated specs.
LOCK_SHA256 = '9aa856beac2a619fcfe56abbe0029ade18b0244657072efc999163fd65efb481'


class SpecNotFoundError(FileNotFoundError):
    exit_code = EXIT_SPEC_NOT_FOUND


class MissingBaselineError(SpecNotFoundError):
    """The model spec is sealed and valid, but nothing has been measured for it yet."""


class TamperedSpecError(RuntimeError):
    exit_code = EXIT_TAMPERED_SPEC


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


@dataclass(frozen=True)
class SpecBundle:
    hw: Mapping
    model: Mapping  # extracted model plus the separately sealed resident_ledger
    baseline: Mapping
    verified_hashes: Mapping

    def __iter__(self):
        return iter((self.hw, self.model, self.baseline))


@dataclass(frozen=True)
class HostBundle:
    hw: Mapping
    host: Mapping
    model: Mapping  # extracted model plus the separately sealed resident_ledger
    verified_hashes: Mapping


def default_specs_dir():
    return Path(__file__).resolve().parent.parent / 'specs'


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata(raw, obj):
    canonical = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {'bytes': len(raw), 'sha256_raw': hashlib.sha256(raw).hexdigest(),
            'sha256_canonical': hashlib.sha256(canonical).hexdigest()}


def verify_spec_hash(path, specs_dir, lock_map, raw, obj):
    rel = path.relative_to(specs_dir).as_posix()
    actual = metadata(raw, obj)
    if lock_map.get(rel) != actual:
        raise TamperedSpecError(f'{rel}: size/raw/canonical SHA-256 mismatch')
    return actual['sha256_raw']


def _read(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, 'rb') as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise TamperedSpecError(f'not a regular file: {name}')
        raw = stream.read()
    obj = strict_loads(raw)
    if not isinstance(obj, dict):
        raise TamperedSpecError(f'not a JSON object: {name}')
    return raw, obj


def _identity(rel, obj):
    if rel == SCHEMA:
        if '$schema' not in obj:
            raise TamperedSpecError('missing schema declaration')
        return
    role, filename = rel.split('/')
    if not filename.endswith('.json') or not SAFE_ID.fullmatch(filename[:-5]):
        raise TamperedSpecError(f'unsafe spec path: {rel}')
    if rel in CATALOGS:
        if obj['schema_version'] != '1.0' or 'spec_type' in obj:
            raise TamperedSpecError(f'invalid catalog: {rel}')
        return
    if rel == f'hw/{HOST_SPEC_ID}.json':
        if (type(obj['schema_version']) is not int or obj['schema_version'] != 1 or
                obj['spec_id'] != HOST_SPEC_ID or obj['spec_type'] != 'host'):
            raise TamperedSpecError(f'wrong spec identity, role or version: {rel}')
        validate_host_profile(obj)
        return
    if (type(obj['schema_version']) is not int or obj['schema_version'] != 1 or
            obj['spec_id'] != filename[:-5] or obj['spec_type'] != ROLES[role]):
        raise TamperedSpecError(f'wrong spec identity, role or version: {rel}')
    if role == 'hw':
        validate_hardware(obj)
    elif role == 'baselines':
        validate_baseline(obj)
    elif role == 'ram':
        ram_tier.validate(obj)


def _lock(fd, root, lockfile):
    path = root / 'LOCKFILE.json' if lockfile is None else Path(lockfile).absolute()
    if path.parent != root:
        raise TamperedSpecError('lockfile must be inside specs directory')
    raw, lock = _read(fd, path.name)
    files = lock['files']
    if (set(lock) != {'schema_version', 'file_count', 'files'} or
            type(lock['schema_version']) is not int or lock['schema_version'] != 1 or
            type(lock['file_count']) is not int or not isinstance(files, dict) or
            lock['file_count'] != len(files) or not files):
        raise TamperedSpecError('invalid lockfile format/count')
    for rel, entry in files.items():
        if not isinstance(entry, dict) or type(entry.get('bytes')) is not int:
            raise TamperedSpecError(f'invalid lock entry: {rel}')
    return files, hashlib.sha256(raw).hexdigest()


def snapshot(specs_dir=None, *, sealing=False, lockfile=None):
    """Use directory descriptors, never follow role/file symlinks or reopen verified bytes."""
    root = Path(specs_dir).absolute() if specs_dir is not None else default_specs_dir()
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    docs, entries = {}, {}
    try:
        fd = os.open(root, flags)
        try:
            lock, lock_digest = (None, None) if sealing else _lock(fd, root, lockfile)
            if set(os.listdir(fd)) - {*ROLES, SCHEMA, 'LOCKFILE.json'}:
                raise TamperedSpecError('unexpected inventory in specs root')
            for role in (*ROLES, None):
                sub = os.open(role, flags, dir_fd=fd) if role else os.dup(fd)
                try:
                    names = sorted(os.listdir(sub)) if role else [SCHEMA]
                    if not names:
                        raise TamperedSpecError(f'empty role: {role}')
                    for name in names:
                        rel = f'{role}/{name}' if role else name
                        raw, obj = _read(sub, name)
                        if lock is not None:
                            verify_spec_hash(root / rel, root, lock, raw, obj)
                        _identity(rel, obj)
                        docs[rel] = obj
                        entries[rel] = metadata(raw, obj) if sealing else lock[rel]
                finally:
                    os.close(sub)
        finally:
            os.close(fd)
        if lock is not None and lock.keys() != docs.keys():
            raise TamperedSpecError('missing or unsealed inventory')
        if not CATALOGS <= docs.keys():
            raise TamperedSpecError('missing generated catalogs')
        catalog = 'baselines/lifted_w33_hot_catalog.json'
        lift = docs[catalog]
        tiles = docs['baselines/optimal_tiles.json']
        hw_digest = entries[f"hw/{lift['hw_id']}.json"]['sha256_raw']
        if (lift['hw_sha256'] != hw_digest or tiles['sha256']['hw'] != hw_digest or
                tiles['sha256']['model'] != entries[f"models/{tiles['model_id']}.json"]['sha256_raw'] or
                tiles['sha256']['catalog'] != entries[catalog]['sha256_raw']):
            raise TamperedSpecError('stale derived catalog inputs')
        for rel, obj in docs.items():
            if rel.startswith('plans/'):
                hw = docs[f"hw/{obj['hw_id']}.json"]
                model = docs[f"models/{obj['spec_id']}.json"]
                tp = hw['topology']['tp']
                if (tp != model['serving_config']['tp'] or tp != model['tp_sharding_summary']['tp']
                        or tp != len(obj['ranks']) or [r['rank'] for r in obj['ranks']] != list(range(tp))):
                    raise TamperedSpecError('inconsistent TP or resident ranks')
            elif rel.startswith('models/') and 'plans/' + rel.split('/')[1] not in docs:
                raise TamperedSpecError('missing resident plan')
            elif rel.startswith('ram/'):
                model, plan = docs[f"models/{obj['spec_id']}.json"], docs[f"plans/{obj['spec_id']}.json"]
                if (obj['hw_id'] != plan['hw_id'] or obj['world'] != docs[f"hw/{obj['hw_id']}.json"]['topology']['tp'] or
                        obj['expert_bytes_by_layer'] != model['prune_summary']['bytes_per_routed_expert_full_per_layer']):
                    raise TamperedSpecError('ram spec does not belong to its model or cards')
                cards = ram_tier.simulate(obj)['memory']['cards_bytes']
                if any(abs(a-r['used']) > 1 << 20 for a, r in zip(cards, plan['ranks'])):
                    raise TamperedSpecError('ram spec memory differs from the measured load')
            elif rel.startswith('baselines/') and rel not in CATALOGS:
                plan = docs[f"plans/{obj['model_id']}.json"]
                if obj['hw_id'] != plan['hw_id'] or obj['tp'] != len(plan['ranks']):
                    raise TamperedSpecError('inconsistent baseline binding')
        if not sealing and lock_digest != LOCK_SHA256:
            raise TamperedSpecError('unreviewed LOCKFILE.json digest')
        return docs, entries
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, RecursionError) as exc:
        raise TamperedSpecError(f'invalid sealed inventory: {exc}') from exc


def load_lockfile(specs_dir=None):
    return snapshot(specs_dir)[1]


def list_specs(specs_dir=None):
    docs, _ = snapshot(specs_dir)
    out = {role: sorted(obj['spec_id'] for name, obj in docs.items()
                        if name.startswith(role + '/') and name not in CATALOGS) for role in ROLES}
    out['host'] = sorted(obj['spec_id'] for name, obj in docs.items()
                         if name.startswith('hw/') and obj.get('spec_type') == 'host')
    out['hw'] = [spec_id for spec_id in out['hw'] if spec_id not in out['host']]
    return out


def list_hw(specs_dir=None):
    return list_specs(specs_dir)['hw']


def list_models(specs_dir=None):
    return list_specs(specs_dir)['models']


def list_baselines(specs_dir=None):
    return list_specs(specs_dir)['baselines']


def load_ram(model_id, specs_dir=None):
    if not isinstance(model_id, str) or not SAFE_ID.fullmatch(model_id):
        raise TamperedSpecError(f'unsafe spec ID: {model_id!r}')
    docs, entries = snapshot(specs_dir)
    rel = f'ram/{model_id}.json'
    if rel not in docs:
        raise SpecNotFoundError(f'no RAM spec for {model_id}')
    return docs[rel], entries[rel]['sha256_raw']


def load_host_bundle(model_id, hw_id='3x_mi50_gfx906', specs_dir=None):
    """Load a sealed (gfx906 hw, host offload profile, model + resident ledger) triple."""
    for name in (hw_id, model_id):
        if not isinstance(name, str) or not SAFE_ID.fullmatch(name):
            raise TamperedSpecError(f'unsafe spec ID: {name!r}')
    docs, entries = snapshot(specs_dir)
    try:
        hw = docs[f'hw/{hw_id}.json']
        host = docs[f'hw/{HOST_SPEC_ID}.json']
        model = docs[f'models/{model_id}.json']
        ledger = docs[f'plans/{model_id}.json']
    except KeyError as exc:
        raise SpecNotFoundError(f'unknown spec: {exc}') from exc
    if (hw.get('spec_type') != 'hardware' or host.get('spec_type') != 'host' or
            'resident_ledger' in model or
            ledger['hw_id'] != hw_id or ledger['spec_id'] != model_id or
            ledger['spec_id'] != model['spec_id']):
        raise TamperedSpecError('wrong host bundle role or identity')
    return HostBundle(_freeze(hw), _freeze(host), _freeze(dict(model, resident_ledger=ledger)),
                      _freeze({rel: m['sha256_raw'] for rel, m in entries.items()}))


def load_bundle(hw_id, model_id, baseline_id=None, verify_lock=True, specs_dir=None):
    for name in (hw_id, model_id, *(() if baseline_id is None else (baseline_id,))):
        if not isinstance(name, str) or not SAFE_ID.fullmatch(name):
            raise TamperedSpecError(f'unsafe spec ID: {name!r}')
    if verify_lock is not True:
        raise TamperedSpecError('unverified bundles are disabled')
    docs, entries = snapshot(specs_dir)
    try:
        hw = docs[f'hw/{hw_id}.json']
        model = docs[f'models/{model_id}.json']
        ledger = docs[f'plans/{model_id}.json']
        if baseline_id is None:
            mine = [doc for rel, doc in docs.items() if rel.startswith('baselines/') and rel not in CATALOGS
                    and (doc['model_id'], doc['hw_id']) == (model_id, hw_id)]
            if not mine:
                raise MissingBaselineError(f'no measured baseline for {model_id} on {hw_id} yet')
            if len(mine) > 1:
                raise TamperedSpecError(f'more than one baseline for {model_id}')
            base = mine[0]
        else:
            base = docs[f'baselines/{baseline_id}.json']
    except KeyError as exc:
        raise SpecNotFoundError(f'unknown spec: {exc}') from exc
    if (base.get('spec_type') != 'baselines' or base['model_id'] != model_id or
            base['hw_id'] != hw_id or 'resident_ledger' in model):
        raise TamperedSpecError('wrong baseline role or bundle identity')
    if base.get('format') == MEASURED_FORMAT:
        base = dict(base, workloads={name: dict(wl, kernels={**wl['kernels'], **merged_buckets(name, wl)})
                                     for name, wl in base['workloads'].items()})
    return SpecBundle(_freeze(hw), _freeze(dict(model, resident_ledger=ledger)), _freeze(base),
                      _freeze({rel: m['sha256_raw'] for rel, m in entries.items()}))
