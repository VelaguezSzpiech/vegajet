# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen quality schedule and artifact identities. No transport or hardware access."""
from dataclasses import asdict
import importlib.metadata
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from types import FunctionType, ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
HY = HERE.parents[1]
QUALITY = HY / 'quality'
PROTOCOL = HERE.parent / 'protocol'
ROOT = HY.parents[1]
sys.path[:0] = [str(QUALITY), str(HERE.parent), str(HY.parent), str(PROTOCOL)]
import paired as frozen
import grade as grades
from grade import canonical
from suite import suite
from transport import localhost
from vegajet_onboard import parse_gguf_header, tensor_nbytes
import live
from canary import sha, write
from compare import require
from cases import fingerprint
from pack_identity import (ADAPTER, TIMED_PACKS, NUMERIC, QUALITY_PACKS, Q08_NUM,
                           Q08_READER, checked, numeric)
from transcript import Q08_PAYLOAD, weight_kind
import natural

text=numeric.load(HY/'hy41_text.py')
strict_json=text.strict_json


def validated_parse(value):
    """Keep the original size, Unicode and duplicate checks, then refuse rounded values."""
    parsed=grades.parse(value)
    if canonical(parsed)!=canonical(strict_json(value)):
        raise ValueError('inconsistent numeric representation')
    return parsed


def bind(original,**bindings):
    """Retain frozen code and state without replacing imports in another caller."""
    f=FunctionType(original.__code__,dict(original.__globals__,**bindings),original.__name__,
                   original.__defaults__,original.__closure__)
    f.__kwdefaults__=original.__kwdefaults__
    return f


# The pilot and confirmation share the same task and grader source freeze.
# Both arms apply an identical numeric precondition to final answers and calls.
paired=ModuleType('_hy41_campaign_paired')
paired.__dict__.update(vars(frozen))
paired.grade=bind(frozen.grade,parse=validated_parse)
paired.check_call=bind(frozen.check_call,parse=validated_parse)
paired.trial=bind(frozen.trial,grade=paired.grade,check_call=paired.check_call)


def observed_grade(*args,**kwargs):
    """Keep the original score and record a worker timeout separately."""
    timeout=False
    def run(*cmd,**options):
        nonlocal timeout
        try:
            return subprocess.run(*cmd,**options)
        except subprocess.TimeoutExpired:
            timeout=True
            raise
    worker=SimpleNamespace(run=run,TimeoutExpired=subprocess.TimeoutExpired)
    score=bind(paired.grade,subprocess=worker)(*args,**kwargs)
    return score,timeout

FREEZE = '307d402f14834a495045506f6dce731b0e3f657fc5b28e1771ee3fba0e3cacd7'
RAW5 = '8807c1dab3452ad0a9ba4d9a2b08e88d0b4c87a6a06214ac0326f1024dde1f21'
HOST = '77ed1a090232de4c4a4e992377e7a47cf9313ba6e011380fbb9aa9ae6be6293f'
RUNTIME = 'ce3912489999927d05c491e2bb48ff34c6383fe5996dcfc5edcc6e3bca470bec'
ASSETS = 'a90fa360bef547964a5bc814b8f01cd33d00505ecb7950414d5e8f9bbdae716a'
WEIGHTS = '2ebe20b51e3e5ec996cd66705e81f98f06468bbf39ea9286798b3eae45a934b2'
FULL_WEIGHTS = '495099cda705776d4b2fa31c7491105404c429088fa82ed5c7be52dd22afbe1f'
BUCKET = live.ROOT / 'cert-1229-1229'
ARCHIVE = BUCKET / 'live5-readonly'
# A trace capability must be proved on a sealed binary. The original host's
# pipe-only prefill cancellation lacks a verifiable diagnostic END.
REVIEWED = {
    **{pin:dict(entry,archive=BUCKET/entry['archive'])
       for pin,entry in (TIMED_PACKS | QUALITY_PACKS).items()},
    RAW5:dict(host=HOST,runtime=RUNTIME,assets=ASSETS,archive=ARCHIVE,marked_prefill=False,
              adapter='f211b81d4ae9b70ff0989e5c3c327c2d88917eb978bd9e33218c1c069a4d022e'),
}


def reviewed(pin):
    require(pin in REVIEWED, 'unreviewed quality pack')
    return REVIEWED[pin]


MANIFEST = BUCKET / 'quality_transport/controls/freeze.json'
SOURCE = [*sorted(HERE.glob('*.py')), *sorted(QUALITY.glob('*.py')), QUALITY / 'transport/localhost.py',
          HY / 'hy41_serve.py', HY / 'hy41_text.py', HY / 'chat_template.jinja', HY.parent / 'vegajet_onboard.py',
          ROOT / 'vegajet-run', HY.parent / 'vegajet_router.py', HY.parent / 'gguf_slice.py',
          ROOT / 'engines/engines.json',
          *(PROTOCOL / name for name in ('workload.py', 'http_probe.py', 'evidence.py','measure.py',
                                         'stream_events.py','admissions.py','pack_identity.py','numeric.py')),
          *(HERE.parent / name for name in ('live.py', 'attest.py', 'transcript.py', 'drain.py', 'proposals.py')),
          *(HY / 'determinism' / name for name in ('cases.py', 'compare.py', 'canary.py','cancel/strict.py'))]
PILOT = 'standalone'


def launch_sources(pack):
    build = pack / 'build/engines/hy41'
    alternative=[build/'overlay.so',build/'models.size'] if sha(pack/'live.sha256')==Q08_NUM else []
    return [*SOURCE, MANIFEST, build/'hy41_flash', build/'hy41_serve.py',
            build/'hy41_text.py', build/'tokenizer.json', build/'chat_template.jinja',
            build/'arm.txt', pack/'engines/vegajet_profiles.json', *alternative]


def digest(data):
    return paired.digest(canonical(data))


def verify_freeze(tokenizer):
    require(sha(MANIFEST) == FREEZE, 'unrecognized pilot manifest')
    frozen = strict_json(MANIFEST.read_bytes())
    # Both splits have been frozen before pilot inference. A separate gate
    # controls when the confirmation prompts may go to the server.
    require(canonical(paired.freeze(tokenizer)) == canonical(frozen), 'quality source or dependency drift')
    cases = [case for split in ('pilot','confirmation') for case in suite(split)]
    require(len(cases) == len({case.id for case in cases}) == 120 and all(
        frozen['tasks'][case.id] == dict(task=digest(asdict(case)), prompt=paired.digest(case.prompt.encode()))
        for case in cases), 'pilot identity differs')
    return frozen


def selections(experiment, blocks, arm, split='pilot', cold=False):
    """Fixed ordinal mapping. Order cannot depend on grades, completions or elapsed time."""
    require(split in ('pilot', 'confirmation'), 'invalid task split')
    if experiment == PILOT:
        require(split == 'pilot', 'confirmation requires a preregistered comparison')
        require(arm in ('stock', 'high', 'no_think', 'route'), 'invalid standalone setting')
        for index, case in enumerate(suite('pilot')):
            yield index, case, dict(id=case.id, split='pilot', comparison=PILOT, cold=cold,
                                    block=0, leg=0, arm=arm)
        return
    require(experiment in paired.PAIRS and blocks in (3, 5), 'invalid experiment or blocks')
    for index, (case, slot) in enumerate(paired.schedule(split, experiment, cold, blocks)):
        yield index, case, slot


def source_hashes():
    return {str(p.relative_to(ROOT)): sha(p) for p in SOURCE}


def prepare_client(a,identity,load):
    """Load CPU-only text state before the final startup sample, never a prompt."""
    begin=time.monotonic_ns()
    tokenizer=live.BUILD/'tokenizer.json'
    require(sha(tokenizer)==identity['identities']['tokenizer'],'unreviewed tokenizer')
    prepared=load(tokenizer)
    checked(a.pin,live.PACK,quality='Q08' if a.pin==Q08_NUM else None)
    require(sha(tokenizer)==identity['identities']['tokenizer'] and
            source_hashes()==identity['sources'] and identity['sealed']==a.pin,
            'release or client changed during CPU preparation')
    end=time.monotonic_ns()
    client=live.initialize(a)
    client.report['cpu_setup_ns']=[begin,end]
    return client,prepared


def overlay_layout(files,quality=None):
    """Reconstruct the archived and repaired layouts without confusing their coverage."""
    directory = {}
    base, binary, table = [Path(files[i]['file']) for i in (0, 5, 6)]
    require(sha(table)==files[6]['sha256'],'overlay table drift')
    if quality is not None:
        require(quality['experiment']=='Q08' and quality['reader']==Q08_READER and
                files[5]['sha256']==Q08_PAYLOAD and
                sha(binary.parent/'receipt.json')==quality['receipt'] and
                sha(BUCKET/'q08-eval/verify/evidence/proof.json')==quality['proof'],
                'different Q08 proof, reader or payload')
    parse_gguf_header(base, directory=directory)
    start = directory['size'] - directory['payload']
    total = prior = missing = partial = heads = groups = 0
    seen = set()
    for line in table.read_text().splitlines():
        dst, size, offset, checksum, name = line.split()
        dst, size, offset = int(dst), int(size), int(offset)
        shape, kind, rel = directory['names'][name]
        full = tensor_nbytes(shape, kind)
        if quality is not None:
            require(full==size and offset==prior,'incomplete Q08 head range or noncompact payload')
            if re.fullmatch(r'blk\.\d+\.attn_[kv]_b\.weight',name):
                require(shape[2] in (32,64) and shape[3]==1,'different Q08 head geometry')
                heads+=shape[2]
                groups+=1
        if size != full:
            require(re.fullmatch(r'blk\.\d+\.attn_[kv]_b\.weight', name) and
                    shape[2] in (32, 64) and size * shape[2] == full, 'unknown partial tensor')
            missing += full-size
            partial += 1
        require(kind == 8 and name not in seen and start + rel == dst
                and offset >= prior and offset + size <= binary.stat().st_size
                and re.fullmatch('[a-f0-9]{64}', checksum) and dst % 32 == size % 32 == 0,
                'overlay row incompatible with pinned base')
        total += size
        prior = offset + size
        seen.add(name)
    if quality is not None:
        require(len(seen)==quality['rows']==339 and total==binary.stat().st_size==quality['bytes']==3783942144
                and groups==84 and heads==quality['heads']==4608 and not partial and not missing,
                'incorrect full-head byte-range identity')
        return dict(tensors=len(seen),bytes=total,layout=directory['layout'],partial=0,
                    missing_bytes=0,scope='Q08 exact full-head overlay',full_overlay=True,heads=heads,
                    reader=Q08_READER,proof=quality['proof'],receipt=quality['receipt'])
    require(len(seen) == 339 and total == 3232665600 and partial == 84 and missing == 551276544,
            'incorrect hybrid byte-range identity')
    return dict(tensors=len(seen), bytes=total, layout=directory['layout'], partial=partial,
                missing_bytes=missing, scope='historical partial overlay', full_overlay=False)


def weight_scope(identity):
    require(identity['experiment']=='Q08' and
            identity['overlay_layout']['full_overlay'] is (identity['sealed']==Q08_NUM),
            'foreign Q08 classification')
    return 'stock vs '+weight_kind(identity['sealed'],False)+' on separate launches'


def identities(build, assets, a):
    """Bind the suite identities to the release's independently hashed artifact list."""
    pack=reviewed(a.pin)
    alternative=a.pin==Q08_NUM
    separate=getattr(a,'quality_only',False)
    diagnostic=getattr(a,'q08_diagnostic',False)
    require(not diagnostic or (alternative and not separate and a.split=='pilot'),
            'Q08 diagnostic requires the repaired numeric release')
    if alternative:
        require(a.experiment=='Q08' and (separate or diagnostic) and not a.cold and a.blocks==1,
                'Q08 release is only for natural quality assessment or diagnostic replay')
        checked(a.pin,pack['archive'],quality='Q08')
    require(sha(assets) == pack['assets'] and sha(pack['archive']/'live.sha256')==a.pin,
            'reviewed quality manifest required')
    require(sha(build/'hy41_flash') == pack['host'] and sha(build/'runtime.sha256') == pack['runtime'],
            'reviewed quality runtime required')
    require(sha(build/'arm.txt') == 'd5b6b2f3808754feca21fb40aa0dc57030a6b501f46aa569d459b614764a8bb6',
            'wrong proposal policy')
    manifest = strict_json(assets.read_bytes())
    files = manifest['files']
    rows = ''.join(f"{r['sha256']}  {r['file']}\n" for r in files)
    require(len(files) == 7 and paired.digest(rows.encode()) == (FULL_WEIGHTS if alternative else WEIGHTS),
            'foreign weight or overlay assets')
    require(sha(build/'hy41_serve.py')==pack['adapter']==
            sha(pack['archive']/'build/engines/hy41/hy41_serve.py'),'different archived HTTP adapter')
    if build==live.BUILD:
        checked(a.pin,live.PACK,quality='Q08' if alternative else None)
        require(sha(HY/'hy41_serve.py')==(ADAPTER if alternative else pack['adapter']),
                'stale HTTP adapter for live collection')
        require(sha(build/'guarded.py')==live.attest.PAIRED_GUARD,
                'task certification requires a timed guard with isolated child diagnostics')
    intended=numeric.HARDENED if a.pin in NUMERIC or alternative else numeric.BASE
    require(sha(build/'hy41_text.py')==intended and
            sha(build/'chat_template.jinja')==sha(HY/'chat_template.jinja'),'adapter source mismatch')
    require((build/'diagnostic').read_text().strip() == '1', 'diagnostic pack required')
    frozen = verify_freeze(build / 'tokenizer.json')
    hashes = [r['sha256'] for r in files]
    pins = dict(build=pack['host'], runtime=pack['runtime'], adapter=pack['adapter'],pack=digest(hashes[:2]),
                engram=hashes[2], draft=digest(hashes[3:5]), tokenizer=frozen['tokenizer'],
                template=frozen['sources']['chat_template.jinja'],
                settings=digest(dict(limits=paired.LIMITS, temperature=0, drafts=True, trace=a.trace,
                                     reset=a.reset, cache='off', cold=a.cold, freeze=FREEZE)))
    layout = None
    if a.experiment == 'Q08':
        layout = overlay_layout(files,manifest['quality'] if alternative else None)
        pins.update(compatible_pack=pins['pack'], overlay=digest(hashes[5:7]))
    require(all(re.fullmatch('[0-9a-f]{64}', value) for value in pins.values()), 'missing identity')
    if separate:
        require(a.blocks==1 and not a.cold and a.experiment in paired.PAIRS,
                'different quality-only selection')
    return dict(identities=pins, overlay_layout=layout, versions=dict(
        jsonschema=importlib.metadata.version('jsonschema'), jinja=frozen['jinja'], python=frozen['python']),
        manifest=FREEZE, sealed=a.pin, assets=pack['assets'], sources=source_hashes(), experiment=a.experiment,
        marked_prefill=pack['marked_prefill'],
        blocks=a.blocks if a.experiment != PILOT and not a.cold else 1,
        arm=a.arm if a.experiment == PILOT else None, proposal_arm=(build/'arm.txt').read_text().strip(),
        split=a.split, cold=a.cold, route=a.route, reset=a.reset, trace=a.trace, limits=paired.LIMITS,
        **(dict(natural=natural.registration(a.experiment)) if separate else {}),
        **(dict(q08_diagnostic=weight_kind(a.pin,not a.overlay)) if diagnostic else {}))


def assess(row):
    """Check that the predeclared settings and solve decision still agree with the stored evidence."""
    require(all(type(row[k]) is int and row[k] >= 0 for k in
                ('ordinal','passed','total','retries','calls','generated','discarded','native_generated','reason_tokens'))
            and all(type(row[k]) is bool for k in ('solved','final'))
            and row['status'] in {'invalid','timeout','transport','length','wrong','solved'}
            and type(row['solved']) is bool and row['solved'] == (row['status'] == 'solved')
            and 0 <= row['passed'] <= row['total'] and row['total'] > 0
            and row['solved'] == (row['final'] and row['passed'] == row['total'])
            and row['retries'] == 0 and 0 <= row['calls'] <= paired.LIMITS['calls']
            and 0 <= row['generated'] <= paired.LIMITS['tokens']
            and row['generated'] + row['discarded'] == row['native_generated']
            and row['native_generated'] == sum(x['native_tokens'] for x in row['observations'])
            and row['calls'] <= len(row['turns']) and row['calls'] <= sum(x.get('tool_count',0) for x in row['observations'])
            and 0 <= row['reason_tokens'] <= row['generated']
            and all(type(row[k]) in (float,int) and math.isfinite(row[k]) and row[k]>=0
                    for k in ('wall_s','end_to_end_s','grade_overhead_s','cooling_s','startup_s','request_s'))
            and 0 < row['wall_s'] <= row['end_to_end_s']
            and (row['wall_s'] < paired.LIMITS['seconds'] or row['status']=='timeout')
            and abs(row['end_to_end_s']-row['cooling_s']-row['grade_overhead_s']
                    -row['request_s']-row['startup_s']) < 1e-5
            and (row['cold'] or row['startup_s'] == 0)
            and abs(row['wall_s'] - row['request_s'] -
                    (row['startup_s'] + row['cooling_s'] if row['cold'] else 0)) < 1e-5,
            'invalid trial outcome')
    if row['final']:
        require(row['turns'] and row['status'] in ('solved','wrong','timeout')
                and re.fullmatch('[0-9a-f]{64}', row['answer_sha256'])
                and row['answer_sha256'] == row['observations'][-1]['content_sha256'],
                'missing final answer digest')
    else:
        require(not row['passed'] and row['answer_sha256'] is None, 'credited missing final')
