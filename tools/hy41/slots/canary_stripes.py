#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Evidence and admission for the four-row native stock trial. No independent reservation."""
import os
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import stripe_results as results
from stripe_results import probe,require,same,NAMES,SLOTS,SERIAL_PIN,WIDTH
from canary_slots import BULK,MODEL,CONTEXT,BUDGET,SUP,sha,validated_manifest
from drain import strict_json

CANARY='slots/stripes-v4-p1'
PROOFS='slots/stripes-proof-p1'
PLANNER='slots/stripes-room1'
CASES={name:len(c.prompt) for name,c in SLOTS.items()}
PINS={
    **probe.PINS,
    CANARY+'/build/hy41_flash':'0fbe6bb6c3c51091473c6a674f73fa9c47cf5da02415fbd70d4a5e1a29564d49',
    CANARY+'/runtime.sha256':'2a4870beef494bd9753ac0fe34ec1e8d2e4106f5f41e6120b40c12226a8b4de5',
    CANARY+'/guard.sha256':'6b41940fbcfaf8751dcce31854aadf7c0dc0816494014012c3127aee3b698b94',
    CANARY+'/candidate.sha256':'1b8ae95106dbf2d2526506e9f275e34e3332338205998f908f67253cda039d10',
    CANARY+'/inputs.sha256':'978295b2e653924b795203e8bf6b2822f3a010dce402ad5ef882ad361024cb5f',
    PROOFS+'/proofs.sha256':'f0e69ba4681786edc0d71d854948a922c891448fc1ff1a0110332ceb56b6887e',
    PROOFS+'/fixtures.sha256':'735dcdb49cdf153af4dbb479ddd78684c0e944be791ec692d243d2320b2ee7f0',
    PLANNER+'/binary.sha256':'5f37ae050134d8c5f4471c415b8fe81a4e74421bdf9fd3061480a889271fd38e',
    PLANNER+'/sources.sha256':'755d2fcf24d55cb26dc63257fd04688ce4b5a545ae406543146aee2c34e9ec1c',
    PLANNER+'/room.log':'35495ee8c64738bebf31ba9cfed6c30542f9711386e753b49186ea5d84dd8648',
    'serialfour1a/serial.json':'67eeae7e84100bb19c07995798804f0c1635a1dfe4c21731970e511c4ad01d39',
    'serialfour1a/live.json':SERIAL_PIN,
    'serialfour1a/server.log':'52ffd8855c61ee0bf1ca72d74743cf186f34f12aa1fe2330492b619dba4a6ad6',
    'serialfour1a.receipt.sha256':'773041fe6cec4f0b5d996ec0d20c9df64e8f773891a8a695512e394f6875acd9'
}

def sources():
    files=[HERE/'canary_stripes.py',HERE/'stripe_results.py']
    files+=[HERE.parent/'campaign'/(n+'.py') for n in ('stripe_serial','crosscheck','postboot')]
    return {**probe.sources(),**{f.name:sha(f) for f in files}}

def preflight(root,model):
    require(root==BULK and model==MODEL,'unrecognized stripe root')
    paths,kernels=probe.preflight(root,model)
    for k,v in PINS.items():
        require(sha(root/k)==v,'changed stripe input '+k)
    stage,proof,planner=(root/path for path in (CANARY,PROOFS,PLANNER))
    for base in (stage,proof,planner):
        require(base.with_suffix('.rc').read_bytes()==b'0\n','failed preflight '+base.name)
    build=validated_manifest(stage,'runtime.sha256')
    validated_manifest(stage,'inputs.sha256')
    for file in ('guard.sha256','candidate.sha256'):
        validated_manifest(stage,file,stage/'source')
    for file in ('fixtures.sha256','proofs.sha256'):validated_manifest(proof,file)
    for file in ('sources.sha256','binary.sha256'):validated_manifest(planner,file)
    validated_manifest(root,'serialfour1a.receipt.sha256')
    text=(proof/'opt.log').read_text()
    require(not (proof/'absent.list').stat().st_size and
            'PASS independent scalar reference descriptors=378828' in text and
            'PASS M03 actual graphs=48 ' in text and
            'all-rank fences=576 peer gathers=3456 owner packs=1728' in text and
            all(sha(proof/(part+'opt.log'))==sha(proof/(part+'san.log')) for part in ('','turns-')),
            'striped descriptor coverage incomplete')
    require((planner/'room.log').read_text().splitlines()[0]==results.MODE and
            results.BOUND in (planner/'room.log').read_text().splitlines(),'wrong static room')
    runtime=validated_manifest(root/SUP,'runtime.sha256')
    for f in [*kernels,'models.size','arm.txt',*(n+'.txt' for n in probe.CODE)]:
        require([d for p,d in build.items() if p.endswith('/'+f)]==[runtime[f]],
                'different 6n module or launch file '+f)
    return paths,kernels

def controls(root,kernels):
    refs=results.references(root)
    body=(root/'serialfour1a/server.log').read_text()
    loaded=probe.hsacos(body,kernels)
    return refs,None,loaded

def command(root,paths,out):
    return probe.command(root,paths,out,striped=True,names=NAMES)

def fingerprints():
    return {label:case.identity()['sha256'] for label,case in SLOTS.items()}

def recheck_child(slug):
    require(re.fullmatch('slots4[a-z0-9]{1,14}',slug) and os.getuid()>0 and
            os.getenv('GPUQ_CARDS')=='0,1,2' and os.getenv('VJ_ALLOW_GPU')=='1' and
            re.fullmatch('[0-9a-f]{32}',os.getenv('GPUQ_JOB_ID','')),'wrong job or stripe name')
    out=BULK/slug
    require(out.is_dir() and not out.is_symlink() and out.stat().st_uid==os.getuid() and
            out.stat().st_mode&0o077==0,'foreign stripe output')
    probe.no_stop()
    paths,kernels=preflight(BULK,MODEL)
    controls(BULK,kernels)
    r=strict_json((out/'manifest.json').read_bytes())
    native=command(BULK,paths,out)
    expected=dict(job=os.environ['GPUQ_JOB_ID'],command=native,supervisor=probe.entrypoint(slug),
        pins=PINS,modules=sources(),settings=probe.settings(),prompt_sha256=fingerprints(),
        slot_order=list(NAMES),width=WIDTH,context=CONTEXT,budget=BUDGET,stock=True,
        cache='off',speculation=False,outer_drain_verified=False,provisional=True,
        device_certification=False,verdict='FAILED',timeout=145)
    require(set(r)==set(expected)|{'started'} and
            all(same(v,r[k]) for k,v in expected.items()) and
            all(os.getenv(k)==v for k,v in probe.settings().items()) and
            all(sha(out/(k+'.ids'))==v for k,v in fingerprints().items()),
            'altered stripe launch, input or settings')
    return out,native
