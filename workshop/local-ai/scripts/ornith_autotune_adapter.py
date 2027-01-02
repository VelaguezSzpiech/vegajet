#!/usr/bin/env python3
"""Strata evidence adapter for the installed bounded tuning framework.

`validate` previews candidates; `import` admits recorded evidence; `replay` uses
the framework's search and SQLite with a distinct offline protocol. None launches
inference. Missing native PPL/correctness evidence can never be accepted.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import sys
from typing import Any, Mapping, Sequence

PROTOCOL = 'strata-populated64k-v1'
DB_PROTOCOL_REPLAY = 'strata-populated64k-replay-v1'
MI50_BDF = '<pci-0b>'
HASH = re.compile(r'^[0-9a-f]{64}$')
DEFAULTS = {'MTP_DRAFTS':0,'CPU_WORKERS':12,'EXPERT_SLOTS':0,'PREFILL_CHUNK':2048,
            'PACK_MODE':True,'PACK_STREAM':False,'BORROW_STAGING':False,
            'MEMORY_LIMIT_GIB':44,'DPM_POLICY':'auto','KV_TYPE':'fp32',
            'NO_MTP_LOAD':False,'HOST_EMBEDDINGS':False,'ENGINE_CAPABILITIES':[],
            'GATHER_THREADS':4}
REQUIRED = {'MODEL','MODEL_SHA256','ENGINE_SHA256','IMAGE_ID','TOKENIZER_SHA256',
            'PROMPT_SHA256','GPU_BDF','CTX_SIZE','PROMPT_TOKENS','POWER_CAP_W'}
TUNABLE = frozenset({'CPU_WORKERS','MTP_DRAFTS','EXPERT_SLOTS','PREFILL_CHUNK',
                     'PACK_STREAM','BORROW_STAGING','NO_MTP_LOAD','HOST_EMBEDDINGS','GATHER_THREADS'})


class AdapterError(ValueError):
    pass


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',',':'), allow_nan=False).encode()


def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def _require(value: Any, reason: str) -> None:
    if not value: raise AdapterError(reason)


def _positive(value: Any) -> bool:
    return type(value) in (int,float) and math.isfinite(value) and value>0


def validate_config(config: Mapping[str,Any]) -> dict[str,Any]:
    _require(isinstance(config,Mapping),'config must be an object')
    _require(not(set(config)-REQUIRED-set(DEFAULTS)),'unknown config keys')
    _require(REQUIRED<=set(config),'missing immutable identity/workload settings')
    c=json.loads(canonical({**DEFAULTS,**config}))
    _require(isinstance(c['MODEL'],str) and c['MODEL'].strip(),'MODEL identity is required')
    hashes=c['MODEL_SHA256']
    _require(isinstance(hashes,dict) and hashes,'all model shard hashes are required')
    for label,digest in hashes.items():
        _require(Path(label).name==label and HASH.fullmatch(str(digest)), 'model shards require basename and sha256')
    for key in ('ENGINE_SHA256','TOKENIZER_SHA256','PROMPT_SHA256'):
        _require(isinstance(c[key],str) and HASH.fullmatch(c[key]),key+' must be sha256')
    _require(re.fullmatch(r'sha256:[0-9a-f]{64}',str(c['IMAGE_ID'])),'IMAGE_ID must be immutable Docker content ID')
    _require(c['GPU_BDF']==MI50_BDF,'this adapter targets the explicitly selected MI50 BDF')
    _require(type(c['POWER_CAP_W']) is int and c['POWER_CAP_W'] in (100,200),'recorded protocol cap must be 100 W historical or 200 W current')
    _require(type(c['PROMPT_TOKENS']) is int and c['PROMPT_TOKENS']==65536,'real populated prompt must be 65536 tokens')
    _require(type(c['CTX_SIZE']) is int and c['CTX_SIZE']>=65536+3072+64,'context must preserve 64K plus multi-turn headroom')
    for key,low,high in [('CPU_WORKERS',1,24),('MTP_DRAFTS',0,7),('EXPERT_SLOTS',0,256),
                         ('PREFILL_CHUNK',1,4096),('MEMORY_LIMIT_GIB',1,44),('GATHER_THREADS',1,24)]:
        _require(type(c[key]) is int and low<=c[key]<=high,'invalid '+key)
    for key in ('PACK_MODE','PACK_STREAM','BORROW_STAGING','NO_MTP_LOAD','HOST_EMBEDDINGS'):
        _require(type(c[key]) is bool,key+' must be boolean')
    _require(c['DPM_POLICY'] in ('auto','high'),'unsupported DPM policy')
    caps=c['ENGINE_CAPABILITIES']
    _require(isinstance(caps,list) and all(isinstance(x,str) for x in caps),'ENGINE_CAPABILITIES must be a string list')
    c['ENGINE_CAPABILITIES']=sorted(set(caps))
    _require(not c['PACK_STREAM'] or c['PACK_MODE'],'streaming requires pack mode')
    _require(not c['BORROW_STAGING'] or (c['PACK_STREAM'] and 'borrow_transition_fixed' in caps),
             'borrow requires streaming and the checked transition fix')
    _require(not(c['NO_MTP_LOAD'] and c['MTP_DRAFTS']),'MTP drafts require the model MTP block')
    _require(not c['NO_MTP_LOAD'] or 'no_mtp_load' in caps,'selected binary has no declared no-MTP-load support')
    _require(not c['HOST_EMBEDDINGS'] or 'host_embeddings' in caps,'selected binary has no declared host embeddings support')
    _require(c['KV_TYPE']=='fp32' or (c['KV_TYPE']=='fp16' and 'fp16_kv' in caps),'KV type is not implemented by selected binary')
    return c


def expected_identity(config: Mapping[str,Any]) -> dict[str,Any]:
    c=validate_config(config)
    return {'model':{'id':c['MODEL'],'sha256':c['MODEL_SHA256']},
            'engine':{'sha256':c['ENGINE_SHA256']},'image':{'digest':c['IMAGE_ID']},
            'tokenizer':{'sha256':c['TOKENIZER_SHA256']}}


def make_fingerprint(config: Mapping[str,Any]) -> dict[str,Any]:
    value={'schema':1,'protocol':PROTOCOL,'config':validate_config(config)}
    return {**value,'sha256':hashlib.sha256(canonical(value)).hexdigest()}


def verify_fingerprint(record: Mapping[str,Any]) -> dict[str,Any]:
    _require(set(record)=={'schema','protocol','config','sha256'},'invalid fingerprint fields')
    _require(record['schema']==1 and record['protocol']==PROTOCOL,'fingerprint protocol mismatch')
    expected=make_fingerprint(record['config'])
    _require(record==expected,'fingerprint changed or config identity drifted')
    return expected['config']


def _search(framework_root: Path):
    path=Path(framework_root).expanduser().resolve()/'autoresearch/core/search.py'
    _require(path.is_file(),'installed framework core/search.py missing')
    name='_ornith_installed_search_'+sha256_file(path)[:16]
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,path)
        _require(spec and spec.loader,'cannot load installed SearchStrategy')
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module
        spec.loader.exec_module(module)
    return sys.modules[name].SearchStrategy,sha256_file(path)


def _space(space: Mapping[str,Any]) -> dict[str,list[Any]]:
    _require(isinstance(space,Mapping) and space,'finite search_space is required')
    for key,values in space.items():
        _require(key in TUNABLE,'search axis is unsupported or immutable: '+str(key))
        _require(isinstance(values,list) and 1<=len(values)<=32,'axis must have 1..32 finite values')
        _require(len({canonical(x) for x in values})==len(values),'axis values must be unique')
    return dict(space)


def one_factor_neighbors(config: Mapping[str,Any],space: Mapping[str,Any],framework_root: Path) -> list[dict[str,Any]]:
    current=validate_config(config);space=_space(space)
    strategy,_=_search(framework_root)
    out=[]
    for neighbor in sorted(strategy(space).get_neighbors(current),key=lambda n:(n.changed,repr(n.new))):
        try: candidate=validate_config(neighbor.config)
        except AdapterError: continue   # incompatible cross-axis combinations are not runnable neighbors
        _require(sum(current[k]!=candidate[k] for k in current)==1,'framework returned a non-one-factor neighbor')
        out.append(candidate)
    return out


def validate_plan(plan: Mapping[str,Any],framework_root: Path) -> dict[str,Any]:
    _require(isinstance(plan,Mapping) and set(plan)=={'protocol','baseline','max_trials','search_space'},'invalid plan fields')
    _require(plan['protocol']==PROTOCOL,'use the populated Strata protocol, not tuning-runtime-v1')
    _require(type(plan['max_trials']) is int and 1<=plan['max_trials']<=256,'max_trials must be finite in 1..256')
    baseline=validate_config(plan['baseline']);space=_space(plan['search_space'])
    # Validate each requested value, including ones beyond the first neighborhood.
    for key,values in space.items():
        for value in values:
            candidate={**baseline,key:value}
            validate_config(candidate)
    strategy,framework_hash=_search(framework_root);strategy=strategy(space)
    queue=deque([baseline]);visited=set();candidates=[]
    while queue and len(candidates)<plan['max_trials']:
        cfg=queue.popleft();key=strategy.get_config_key(cfg)
        if key in visited: continue
        visited.add(key);candidates.append(make_fingerprint(cfg))
        queue.extend(one_factor_neighbors(cfg,space,framework_root))
    return {'protocol':PROTOCOL,'framework_search_sha256':framework_hash,'max_trials':plan['max_trials'],
            'candidates':candidates,'executes_inference':False,'creates_database':False,
            'quality_gate':'native fixed-reference PPL +1% AND correctness; missing quality is never accepted',
            'preview_note':'bounded breadth-first configuration preview; no score-driven search has run'}


def select_mi50(snapshot: Mapping[str,Any],bdf: str=MI50_BDF) -> dict[str,Any]:
    matches=[g for g in snapshot.get('amd_gpus',[]) if g.get('bdf')==bdf]
    _require(len(matches)==1,'MI50 BDF absent or ambiguous in recorded AMD GPU inventory')
    gpu=matches[0]
    _require(str(gpu.get('vendor_device','')).lower().replace('0x','')=='1002:66a1','selected BDF is not the MI50 PCI identity')
    return gpu


def _guard_services(snapshot: Mapping[str,Any]) -> dict[str,Any]:
    """bench_record stores guard state under snapshot['services']; fail closed otherwise."""
    services=snapshot.get('services')
    _require(isinstance(services,Mapping),'bench_record services snapshot missing')
    _require(services.get('mi50-guard')=='active','guard inactive in recorded snapshot')
    age=services.get('guard_heartbeat_age_s')
    _require(type(age) in (int,float) and 0<=age<120,'guard heartbeat absent/stale')
    _require('no_gpu_stop' in services and services['no_gpu_stop'] is False,
             'GPU stop-flag state missing or set in recorded snapshot')
    return dict(services)


def _json(path: Path) -> Any:
    try: return json.loads(Path(path).read_text())
    except (OSError,ValueError) as exc: raise AdapterError(f'cannot read JSON evidence {path}: {exc}') from exc


def _artifact(directory: Path,record: Mapping[str,Any]) -> Path:
    _require(isinstance(record,Mapping) and set(record)=={'path','sha256'},'invalid native artifact reference')
    path=Path(record['path']);path=path if path.is_absolute() else directory/path
    _require(HASH.fullmatch(str(record['sha256'])) and path.is_file(),'missing/hashless native artifact')
    _require(sha256_file(path)==record['sha256'],'native artifact hash mismatch: '+str(path))
    return path


def _hash_list(path: Path) -> dict[str,str]:
    result={}
    for line in path.read_text().splitlines():
        fields=line.split(maxsplit=1)
        _require(len(fields)==2 and HASH.fullmatch(fields[0]),'invalid sha256sum artifact')
        label=Path(fields[1].lstrip('*')).name
        _require(label not in result,'duplicate hash artifact label')
        result[label]=fields[0]
    return result


def _check_launch(settings: Mapping[str,Any],config: Mapping[str,Any]) -> None:
    c=config;env=settings.get('container_env',{});args=settings.get('engine_config',{}).get('args',[])
    _require(settings.get('memory_limit')==str(c['MEMORY_LIMIT_GIB'])+'g','container memory limit drift')
    _require(settings.get('dpm_policy')==c['DPM_POLICY'],'DPM policy missing or drifted')
    for key,value in [('--cpu-threads',c['CPU_WORKERS']),('--mtp',c['MTP_DRAFTS']),
                      ('--expert-slots',c['EXPERT_SLOTS']),('--max-context',c['CTX_SIZE'])]:
        _require(args.count(key)==1 and args.index(key)+1<len(args) and args[args.index(key)+1]==str(value),'effective engine argument drift: '+key)
    _require(args.count('--chunk')==1 and args[args.index('--chunk')+1]==str(c['PREFILL_CHUNK']),
             'explicit recorded --chunk required (auto is not a fixed candidate)')
    for key,cfg in [('STRATA_Q36_PACK','PACK_MODE'),('STRATA_Q36_PACK_STREAM','PACK_STREAM'),
                    ('STRATA_Q36_BORROW_STAGING','BORROW_STAGING'),('STRATA_Q36_NO_MTP_LOAD','NO_MTP_LOAD'),
                    ('STRATA_Q36_EMBD_HOST','HOST_EMBEDDINGS')]:
        if key=='STRATA_Q36_PACK': _require(env.get(key)==('1' if c[cfg] else '0'),'pack mode drift')
        else: _require((key in env)==c[cfg],'presence-enabled engine setting drift: '+key)
    _require(int(env.get('STRATA_Q36_GATHER_THREADS',4))==c['GATHER_THREADS'],'gather thread setting drift')


def _evaluate_quality(evidence: Mapping[str,Any]|None,identity: Mapping[str,Any]) -> dict[str,Any]:
    if evidence is None: return {'status':'QUALITY_UNGATED','diagnostic':'native fixed-reference quality evidence missing'}
    if not isinstance(evidence,Mapping): return {'status':'INVALID','diagnostic':'quality evidence must be an object'}
    # Lazy local-module import: validation-only never imports a runtime/quality backend.
    path=Path(__file__).with_name('ornith_quality_gate.py')
    _require(path.is_file(),'quality evaluator module missing')
    spec=importlib.util.spec_from_file_location('_ornith_quality_gate',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    quality=module.evaluate_quality(evidence,identity)
    correctness=module.validate_trial_evidence(evidence.get('trial'),identity)
    quality['correctness_status']=correctness['status']
    quality['correctness']=correctness
    if correctness['status']!='PASS':
        # The validator's FAIL includes integrity/I/O errors: never treat it as a measured rejection.
        quality['status']='QUALITY_UNGATED' if correctness['status']=='UNGATED' else 'INVALID'
        quality['diagnostic']=correctness['diagnostic']
    elif correctness.get('correctness_diagnostic',{}).get('status')=='FAIL':
        quality['correctness_status']='FAIL'
        if quality['status'] in ('PASS','FAIL'):
            quality['status']='FAIL'
            quality['diagnostic']='correctness diagnostic FAIL: '+str(correctness['correctness_diagnostic'].get('detail',''))
    return quality


def import_trial(fingerprint: Mapping[str,Any],runs: Sequence[Mapping[str,Any]],
                 quality_evidence: Mapping[str,Any]|None,*,minimum_repeats: int=3) -> dict[str,Any]:
    """Read existing bench_record/native evidence. No writes, SQLite, inference or process launches."""
    c=verify_fingerprint(fingerprint)
    _require(type(minimum_repeats) is int and minimum_repeats>=3,'at least three independently recorded repeats required')
    result={'protocol':PROTOCOL,'fingerprint_sha256':fingerprint['sha256'],'accepted':False,
            'outcome':'INVALID_EVIDENCE','tps':None,'run_ids':[],'diagnostics':[],
            'executes_inference':False,'creates_database':False}
    rates=[];turn_records=[]
    try:
        _require(isinstance(runs,Sequence) and not isinstance(runs,(str,bytes)) and runs,'recorded runs are required')
        for bundle in runs:
            directory=Path(bundle['run_dir']).resolve();manifest=_json(directory/'manifest.json')
            run_id=manifest.get('id');_require(run_id and run_id not in result['run_ids'],'run IDs must be populated and unique')
            result['run_ids'].append(run_id)
            if manifest.get('status')!='done' or manifest.get('exit_code')!=0:
                result.update(outcome='INCONCLUSIVE',tps=None);result['diagnostics'].append('recorded run did not complete: '+run_id);return result
            _require(manifest.get('uses_gpu') is True,'not a recorded GPU workload')
            _require(manifest.get('context_tokens')==65536,'nominal context drift')
            _require(manifest.get('baseline_run'),'matched baseline run ID is missing')
            for phase in ('before','after'):
                snapshot=_json(directory/f'env-{phase}.json');gpu=select_mi50(snapshot,c['GPU_BDF'])
                services=_guard_services(snapshot)
                if services.get('tripped') or gpu.get('power_cap_w')!=c['POWER_CAP_W']:
                    result.update(outcome='INCONCLUSIVE');result['diagnostics'].append('guard latch or cap policy violation');return result
            if any('guard TRIPPED during run' in str(n) for n in manifest.get('notes',[])):
                result.update(outcome='INCONCLUSIVE');result['diagnostics'].append('guard tripped during run');return result
            pre=_json(directory/'env-before.json');index=next(i for i,g in enumerate(pre['amd_gpus']) if g.get('bdf')==c['GPU_BDF'])
            cap=manifest.get('telemetry_summary',{}).get(f'amd{index}_cap_w',{})
            _require(cap.get('min')==c['POWER_CAP_W'] and cap.get('max')==c['POWER_CAP_W'],'telemetry must show unchanged policy cap')
            _require(manifest.get('verdict') in ('PASS','KEEP','ACCEPTED') and str(manifest.get('correctness','')).startswith('PASS'),
                     'recorder verdict/correctness is not gated')
            turns_path=Path(bundle['turns']);native=_json(Path(bundle['native']));turns=_json(turns_path)
            _require(native.get('schema')==1 and native.get('protocol')==PROTOCOL,'native evidence protocol mismatch')
            _require(native.get('fingerprint_sha256')==fingerprint['sha256'],'native evidence fingerprint drift')
            _require(native.get('identity')==expected_identity(c),'native identity mismatch')
            _require(native.get('manifest_sha256')==sha256_file(directory/'manifest.json'),'manifest changed since native evidence capture')
            _require(native.get('turns_sha256')==sha256_file(turns_path),'turn evidence changed')
            settings_path=directory/'configs/launch-settings.json'
            _require(native.get('launch_settings_sha256')==sha256_file(settings_path),'effective launch settings changed')
            _check_launch(_json(settings_path),c)
            baseline=native.get('baseline',{})
            baseline_path=_artifact(directory,baseline.get('manifest',{}))
            baseline_manifest=_json(baseline_path)
            _require(baseline_manifest.get('id')==manifest['baseline_run'] and baseline_manifest.get('status')=='done'
                     and baseline_manifest.get('exit_code')==0,'matched baseline is absent/incomplete')
            baseline_cfg=verify_fingerprint(baseline.get('fingerprint',{}))
            changes=[k for k in c if baseline_cfg[k]!=c[k]]
            _require(all(k in TUNABLE for k in changes) and len(changes)<=1,'baseline comparison changes more than one tuning factor or immutable identity')
            artifacts=native.get('artifacts',{})
            for name in ('engine_log','engine_hash','model_hashes','image_inspect','prompt'): _require(name in artifacts,'missing native artifact: '+name)
            paths={name:_artifact(directory,artifacts[name]) for name in artifacts}
            hashes=_hash_list(paths['engine_hash']);_require(len(hashes)==1 and next(iter(hashes.values()))==c['ENGINE_SHA256'],'binary hash drift')
            _require(_hash_list(paths['model_hashes'])==c['MODEL_SHA256'],'model shard hash drift')
            inspected=_json(paths['image_inspect']);_require(isinstance(inspected,list) and len(inspected)==1 and inspected[0].get('Id')==c['IMAGE_ID'],'image content drift')
            _require(sha256_file(paths['prompt'])==c['PROMPT_SHA256'],'real prompt artifact differs from frozen workload')
            if c['DPM_POLICY']=='high':
                _require('runtime_snapshot' in paths,'DPM high requires a recorded in-run readback snapshot')
                runtime=_json(paths['runtime_snapshot']);device=select_mi50(runtime,c['GPU_BDF'])
                _require(device.get('dpm_level')=='high' and device.get('power_cap_w')==c['POWER_CAP_W'],
                         'in-run DPM high/policy cap readback missing')
            contexts=re.findall(r'strata-q36: context (\d+) cells',paths['engine_log'].read_text())
            _require(len(contexts)==1 and int(contexts[0])==c['CTX_SIZE'],'native loaded context mismatch or engine restarted')
            _require(isinstance(turns,list) and len(turns)>=3,'cold and two append follow-up turns required')
            _require(turns[0].get('prompt_tokens')==65536,'first turn is not populated 64K')
            for i,turn in enumerate(turns):
                _require(turn.get('finish')=='stop' and bool(str(turn.get('text','')).strip()) and not turn.get('fatal_response'),
                         'partial/error/empty generation cannot be admitted')
                _require(turn.get('measurement_status')=='COUNTS_PRESENT' and turn.get('token_count_source')=='server_usage','missing real server token counts')
                usage=turn.get('server_usage',{});timing=turn.get('server_timings',{})
                n=usage.get('completion_tokens');prompt=usage.get('prompt_tokens');cache=timing.get('cache_n');fresh=timing.get('prompt_n')
                _require(type(n) is int and n>=32 and n==turn.get('completion_tokens'),'completion count missing/too short')
                _require(type(prompt) is int and prompt==turn.get('prompt_tokens') and prompt>=65536,'observed prompt occupancy mismatch')
                _require(type(cache) is int and type(fresh) is int and cache>=0 and fresh>=0 and cache+fresh==prompt,'native fresh/reused counts missing or inconsistent')
                _require((i==0 and cache==0 and fresh==65536) or (i>0 and cache>=65536),'cold/follow-up turn identity or prefix reuse mismatch')
                ms=timing.get('predicted_ms');rate=timing.get('predicted_per_second')
                _require(_positive(ms) and _positive(rate) and timing.get('predicted_n')==n,'native completed decode timing missing')
                _require(abs(rate-n/(ms/1000))<=max(.11,.02*rate),'native rate inconsistent with token/time evidence')
                turn_records.append({'run_id':run_id,'turn':i+1,'kind':'cold' if i==0 else 'follow_up','tps':rate,'fresh':fresh,'reused':cache})
                if i>0: rates.append(rate)
        result['turns']=turn_records
        result['tps']=statistics.median(rates) if rates else None
        if len(result['run_ids'])<minimum_repeats:
            result['outcome']='SMOKE';result['diagnostics'].append('fewer than three independent completed recorded repeats');return result
        quality=_evaluate_quality(quality_evidence,expected_identity(c));result['quality']=quality
        if quality.get('status')!='PASS':
            result['outcome']='QUALITY_UNGATED' if quality.get('status') in ('QUALITY_UNGATED','MISSING') else 'QUALITY_FAILED'
            result['diagnostics'].append(quality.get('diagnostic',result['outcome']))
            return result
        _require(quality.get('metric')=='ppl' and _positive(quality.get('value')) and _positive(quality.get('reference')),
                 'quality PASS has no valid fixed PPL values')
        _require(quality['value']<=1.01*quality['reference'],'PPL exceeds immutable +1% quality ceiling')
        _require(quality.get('correctness_status')=='PASS','coding correctness is not independently passed')
        result.update(outcome='ACCEPTED',accepted=True)
    except (AdapterError,OSError,KeyError,TypeError,ValueError) as exc:
        result.update(outcome='INVALID_EVIDENCE',accepted=False,tps=None);result['diagnostics'].append(str(exc))
    return result


def _framework(framework_root: Path):
    """Import the installed framework's own run_search; never a local copy."""
    root=Path(framework_root).expanduser().resolve()
    paths={name:root/f'autoresearch/{name}.py' for name in ('tuning','core/search')}
    for name,path in paths.items(): _require(path.is_file(),'installed framework '+name+'.py missing')
    if str(root) not in sys.path: sys.path.insert(0,str(root))
    import autoresearch.tuning as tuning
    actual=Path(tuning.__file__).resolve()
    _require(actual==paths['tuning'],'a different autoresearch package is already imported: '+str(actual))
    _require(callable(getattr(tuning,'run_search',None)),'installed framework has no run_search')
    return tuning,sha256_file(paths['tuning']),sha256_file(paths['core/search'])


def _framework_plan(plan: Mapping[str,Any]) -> tuple[dict[str,Any],dict[str,Any]]:
    baseline=validate_config(plan['baseline'])
    return baseline, {'minimum_context':65536,'max_trials':plan['max_trials'],
                      'search_space':_space(plan['search_space']),
                      'strata_protocol':DB_PROTOCOL_REPLAY}


def _prepare_database(path: Path) -> tuple[Path,int]:
    # A replay must never mutate an existing live tuning database or its schema.
    path=Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        path.touch(exist_ok=False)
    except FileExistsError as exc:
        raise AdapterError('replay requires a new database: '+str(path)) from exc
    return path,0


def _mark_database_failed(path: Path,rowid_before: int,diagnostic: str) -> str|None:
    with sqlite3.connect(path) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='tuning_runs'").fetchone():
            return None
        row=db.execute('SELECT run_id FROM tuning_runs WHERE rowid>? ORDER BY rowid LIMIT 1',(rowid_before,)).fetchone()
        if row:
            db.execute("UPDATE tuning_runs SET status='failed',frontier_json=? WHERE run_id=?",
                       (json.dumps({'error':diagnostic}),row[0]));db.commit()
        return row[0] if row else None


def _replay_evidence(plan: Mapping[str,Any],evidence: Mapping[str,Any]) -> tuple[dict[str,Any],dict[str,Any],dict[str,Any],dict[str,Any],float]:
    """Pre-admit the immutable baseline and index accepted replay bundles by fingerprint."""
    _require(isinstance(evidence,Mapping),'evidence must be an object')
    _require(evidence.get('protocol')==PROTOCOL,'evidence protocol must be '+PROTOCOL)
    baseline_cfg=validate_config(plan['baseline']);baseline=evidence.get('baseline')
    _require(isinstance(baseline,Mapping),'evidence.baseline object is required')
    _require(canonical(validate_config(baseline.get('config')))==canonical(baseline_cfg),'evidence baseline config differs from the plan baseline')
    baseline_fp=make_fingerprint(baseline_cfg)
    baseline_result=import_trial(baseline_fp,baseline.get('runs'),baseline.get('quality'))
    _require(baseline_result['outcome']=='ACCEPTED','baseline evidence is not accepted: '+
             ('; '.join(baseline_result.get('diagnostics',[])) or baseline_result['outcome']))
    quality=baseline_result.get('quality',{})
    _require(quality.get('status')=='PASS' and quality.get('metric')=='ppl','baseline quality is not an admitted PPL PASS')
    reference=float(quality['reference']);_require(_positive(reference),'baseline reference PPL must be finite and positive')
    _require(float(quality['value'])==reference,'replay baseline must be the measured fixed PPL reference')
    entries={}
    _require(isinstance(evidence.get('trials',[]),list),'evidence.trials must be a list')
    for item in evidence.get('trials',[]):
        _require(isinstance(item,Mapping) and {'config','runs','quality'}<=set(item),'each trial needs config, runs and quality')
        cfg=validate_config(item['config']);fp=make_fingerprint(cfg)
        _require(fp['sha256'] not in entries,'duplicate replay evidence for '+fp['sha256'])
        entries[fp['sha256']]={'config':cfg,'bundle':item}
    _require(baseline_fp['sha256'] not in entries,'baseline must not also appear as a candidate trial')
    return baseline_cfg,baseline_fp,baseline_result,entries,reference


class _ReplayRunner:
    """run_search-compatible runner that only replays already admitted Strata evidence."""

    def __init__(self,baseline_cfg: Mapping[str,Any],baseline_fp: Mapping[str,Any],
                 baseline_result: Mapping[str,Any],entries: Mapping[str,Any],reference: float):
        self.baseline_cfg=dict(baseline_cfg);self.baseline_fp=baseline_fp
        self.baseline_result=baseline_result;self.entries=entries;self.reference=reference

    def _fail(self,strata: Mapping[str,Any],reason: str) -> dict[str,Any]:
        return {'protocol':PROTOCOL,'outcome':'INVALID_CONFIG','tps':None,'ppl':None,
                'ctx':strata.get('CTX_SIZE'),'observed_context':None,'diagnostic':reason,
                'samples':[],'config':dict(strata)}

    def run_trial(self,cfg: dict[str,Any],*,minimum_context: int) -> dict[str,Any]:
        try:
            strata=validate_config(cfg)
        except (AdapterError,TypeError,ValueError) as exc:
            return {**self._fail(cfg,str(exc)),'outcome':'MODEL_REJECTED'}
        try:
            _require(strata['CTX_SIZE']>=minimum_context and strata['CTX_SIZE']>=65536+3072+64,
                     'candidate context does not preserve the real 64K prompt plus headroom')
            fp=make_fingerprint(strata)
            if fp['sha256']==self.baseline_fp['sha256']:
                result=self.baseline_result
            else:
                item=self.entries.get(fp['sha256'])
                _require(item is not None,'no accepted recorded Strata evidence for candidate '+fp['sha256']+
                         '; refusing to invent a score or launch inference')
                result=import_trial(fp,item['bundle'].get('runs'),item['bundle'].get('quality'))
                recorded_reference=result.get('quality',{}).get('reference')
                if recorded_reference is not None:
                    _require(recorded_reference==self.reference,'immutable baseline reference PPL drifted')
                if result['outcome']=='QUALITY_FAILED' and result.get('quality',{}).get('status')=='FAIL':
                    return {**self._fail(strata,'recorded quality rejection'),'outcome':'MODEL_REJECTED',
                            'evidence':result}
                _require(result['outcome']=='ACCEPTED','recorded evidence for candidate '+fp['sha256']+
                         ' is not accepted: '+('; '.join(result.get('diagnostics',[])) or result['outcome']))
            quality=result['quality'];tps=result['tps']
            _require(quality['metric']=='ppl' and _positive(quality.get('value')) and _positive(quality.get('reference')),
                     'admitted evidence has no finite fixed PPL values')
            _require(float(quality['reference'])==self.reference,'immutable baseline reference PPL drifted: '+
                     repr(quality['reference'])+' != '+repr(self.reference))
            _require(_positive(tps),'admitted evidence has no finite positive decode rate')
            ppl=float(quality['value'])
            return {'protocol':PROTOCOL,'outcome':'OK','tps':float(tps),'ppl':ppl,
                    'ctx':strata['CTX_SIZE'],'observed_context':65536,'diagnostic':'',
                    'samples':[],'config':strata}
        except (AdapterError,OSError,KeyError,TypeError,ValueError) as exc:
            return self._fail(cfg,str(exc))


def search_replay(plan: Mapping[str,Any],evidence: Mapping[str,Any],framework_root: Path,
                  database: Path) -> dict[str,Any]:
    """Offline: bounded framework search over recorded admitted Strata trials, SQLite-persisted."""
    validate_plan(plan,framework_root)
    tuning,tuning_sha,search_sha=_framework(framework_root)
    framework_baseline,framework_plan=_framework_plan(plan)
    baseline_cfg,baseline_fp,baseline_result,entries,reference=_replay_evidence(plan,evidence)
    db_path,rowid_before=_prepare_database(database)
    runner=_ReplayRunner(baseline_cfg,baseline_fp,baseline_result,entries,reference)
    try:
        result=tuning.run_search(framework_baseline,framework_plan,runner,db_path,
                                protocol=DB_PROTOCOL_REPLAY,engine_keys=set(TUNABLE),
                                fingerprint_writer=lambda path,cfg: path.write_text(
                                    json.dumps(make_fingerprint(cfg),indent=2)+'\n',encoding='utf-8'))
    except Exception as exc:
        run_id=_mark_database_failed(db_path,rowid_before,str(exc))
        raise AdapterError('offline replay stopped: '+str(exc)+'; database='+str(db_path)+
                           ('; run_id='+run_id if run_id else '')) from exc
    _require(float(result['reference_ppl'])==reference,'framework search reference PPL differs from the admitted baseline')
    return {**result,'protocol':DB_PROTOCOL_REPLAY,'strata_protocol':PROTOCOL,
            'framework_tuning_sha256':tuning_sha,'framework_search_sha256':search_sha,
            'database':str(db_path),'reference_ppl':reference,
            'executes_inference':False,'launches_process':False,'creates_database':True,
            'evidence_only':True,
            'note':'offline replay of accepted recorded Strata trial bundles; this is not a live sweep'}


def main(argv=None) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    check=sub.add_parser('validate');check.add_argument('--plan',type=Path,required=True)
    check.add_argument('--framework-root',type=Path,required=True)
    ingest=sub.add_parser('import');ingest.add_argument('--fingerprint',type=Path,required=True)
    ingest.add_argument('--evidence',type=Path,required=True,help='JSON runs:[{run_dir,turns,native}], quality:object|null')
    replay=sub.add_parser('replay',help='offline bounded search over recorded admitted Strata trials (no inference)')
    replay.add_argument('--plan',type=Path,required=True)
    replay.add_argument('--evidence',type=Path,required=True,help='JSON baseline/trials bundles for import_trial')
    replay.add_argument('--framework-root',type=Path,required=True)
    replay.add_argument('--database',type=Path,required=True,help='framework SQLite database path')
    args=parser.parse_args(argv)
    try:
        if args.command=='validate': result=validate_plan(_json(args.plan),args.framework_root)
        elif args.command=='replay':
            result=search_replay(_json(args.plan),_json(args.evidence),args.framework_root,args.database)
        else:
            evidence=_json(args.evidence)
            result=import_trial(_json(args.fingerprint),evidence['runs'],evidence.get('quality'))
        print(json.dumps(result,indent=2,allow_nan=False))
        return 0 if args.command in ('validate','replay') or result['accepted'] else 2
    except (AdapterError,OSError,ValueError,KeyError) as exc:
        print(json.dumps({'error':str(exc),'executes_inference':False}),file=sys.stderr);return 2


if __name__=='__main__': raise SystemExit(main())
