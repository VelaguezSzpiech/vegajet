"""Offline grading. Only the JSON value of a final answer reaches the grader."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError('duplicate key')
    return obj


def parse(s):
    if type(s) is not str or len(s.encode()) > 32768:
        raise ValueError('invalid message size/type')
    obj = json.loads(s,object_pairs_hook=unique)
    canonical(obj)  # also rejects nonfinite numbers and invalid Unicode
    return obj


def canonical(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(',',':')).encode()


def check_call(case, index, call):
    if index >= len(case.steps) or type(call) is not dict or set(call) != {'name','arguments'}:
        raise ValueError('unexpected tool call')
    name, args, reply = case.steps[index]
    if call['name'] != name or canonical(parse(call['arguments'])) != canonical(args):
        raise ValueError('wrong tool or arguments')
    return canonical(reply).decode()


def grade(case, text, scratch):
    try:
        obj = parse(text)
    except (ValueError, RecursionError):
        return 0, len(case.tests) or 1
    if not case.tests:
        return int(canonical(obj)==canonical(case.reference)),1
    n = len(case.tests)
    if (type(obj) is not dict or set(obj)!=set(case.reference)
            or any(type(q) is not str or not 0<len(q.encode())<=8192 for q in obj.values())):
        return 0,n
    payload = canonical([obj,[[f,data] for f,data,_ in case.tests]])
    with tempfile.TemporaryDirectory(dir=scratch) as empty:
        try:
            p = subprocess.run([sys.executable,'-ISB',str(Path(__file__).with_name('sql_worker.py').resolve())],
                               cwd=empty,env={},input=payload,capture_output=True,timeout=4)
        except subprocess.TimeoutExpired:
            return 0,n
    if p.returncode:
        raise RuntimeError(f'worker failed closed ({p.returncode}): {p.stderr[:256]!r}')
    rows = json.loads(p.stdout)
    if len(rows)!=n:
        raise RuntimeError('incomplete worker reply')
    return sum(canonical(actual)==canonical(expected) for actual,(_,_,expected) in zip(rows,case.tests)),n
