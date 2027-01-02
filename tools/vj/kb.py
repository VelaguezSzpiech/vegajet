#!/usr/bin/env python3
"""VegaJet institutional memory. All inputs are local, read-only ledgers."""
import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from pathlib import Path

DEFAULT_DB = '/srv/dev-bulk/kb/vegajet_kb.sqlite'
SOURCES = {
    'hy41': ('/srv/dev/projects/hy41-flash', 'DEAD_ENDS.md LEARNED.tsv EXPLAINED.tsv'),
    'qwen4': ('/srv/dev/projects/qwen4-race', 'lanes/DEAD_ENDS.md lanes/SCORES.tsv swarm/TRIALS.md'),
    'ds41': ('/srv/dev/projects/ds41-iq1m', 'DEAD_ENDS.md EXPLAINED.tsv'),
    'nano': ('/srv/dev-bulk/builds/m5n', 'LEARNINGS.md TRIALS.md release/src/tools/m5n/LEARNED.tsv'),
    'ds41-swarm': ('/srv/dev-bulk/vj-ds41-swarm/repo/docs/kb', 'MEASURED_LESSONS.md'),
    'shared': ('/srv/dev/projects/vegajet-ops', 'playbooks.json'),
}
KINDS = ('win', 'dead_end', 'failure_cause', 'hardware_cliff')
SCHEMA = """
CREATE TABLE IF NOT EXISTS entries(
 id TEXT PRIMARY KEY, kind TEXT CHECK(kind IN ('win','dead_end','failure_cause','hardware_cliff')),
 engine TEXT, arch_tags TEXT, regime TEXT CHECK(regime IN ('single','swarm','both')),
 title TEXT, summary TEXT, impact TEXT, source_path TEXT, source_line INT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS by_engine ON entries(engine,kind);
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
 title, summary, arch_tags, engine, impact, content='entries', content_rowid='rowid');
"""
PATTERNS = {
    'moe': r'moe|experts?|mixture of experts|router', 'gdn': r'gdn|gated delta(?:net)?',
    'mla': r'mla|multi head latent attention', 'engram': r'engrams?',
    'dense_gemv': r'dense(?: gemv)?|gemv', 'bar0': r'bar ?0|pcie|all ?reduce',
    'draft': r'drafts?|drafting|speculative|mtp|dflash\d*', 'prefill': r'pre ?fill',
    'thermal': r'thermal|temperatures?|overheat\w*|throttl\w*', 'gfx906': r'gfx906|mi50s?|vega ?20',
    'kv': r'kv(?:cache)?|key value', 'quant': r'quant\w*|i?q\d+\w*|int[248]|fp8|[12438] bit',
    '1m': r'1m|1000000|1048576',
}
TAGS = {k: re.compile(r'\b(?:' + v + r')\b') for k, v in PATTERNS.items()}


def clean(value):
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return ' '.join(str(value).split()) if value is not None else ''


def norm(value):
    return unicodedata.normalize('NFKC', clean(value)).casefold()


def tags(text):
    text = re.sub('[_-]', ' ', norm(text))
    return {k for k, rx in TAGS.items() if rx.search(text)}


def infer(path):
    for key in ('hy41', 'qwen4', 'ds41', 'nano', 'm5n'):
        if key in str(path).lower():
            return 'nano' if key == 'm5n' else key
    return 'shared'


def sources(raw):
    """Accept inline JSON or a manifest path; lists, engine maps and descriptors."""
    if raw.lower() == 'default':
        for name, (root, files) in SOURCES.items():
            for file in files.split():
                yield Path(root, file), name.split('-')[0], None
        return
    data = json.loads(raw if raw.lstrip().startswith(('[', '{')) else Path(raw).read_text())

    def walk(obj, engine=None, regime=None):
        if isinstance(obj, list):
            for item in obj:
                yield from walk(item, engine, regime)
        elif isinstance(obj, str):
            path = Path(obj).expanduser().resolve()
            if path.is_dir():
                for file in sorted(path.iterdir()):
                    if file.suffix.lower() in ('.md', '.tsv') or file.name == 'playbooks.json':
                        yield file, engine or infer(file), regime
            else:
                yield path, engine or infer(path), regime
        elif isinstance(obj, dict):
            for field in ('path', 'paths', 'files', 'sources'):
                if field in obj:
                    yield from walk(obj[field], obj.get('engine', engine), obj.get('regime', regime))
                    return
            for key, value in obj.items():
                if isinstance(value, str) and Path(key).suffix in ('.md', '.tsv', '.json'):
                    yield from walk(key, value, regime)
                else:
                    yield from walk(value, key, regime)
        else:
            raise ValueError('invalid source descriptor')
    yield from walk(data)


class Ledger:
    def __init__(self, db, path, engine, regime=None):
        self.db, self.path, self.engine = db, path, engine
        self.regime = regime or ('swarm' if 'swarm' in str(path).lower() else 'both')

    def add(self, line, kind, title, summary='', impact='', extra='', engine=None, regime=None):
        title, summary, impact = map(clean, (title, summary, impact))
        if not title or not kind:
            return
        engine = norm(engine or self.engine)
        key = '\0'.join(map(norm, (kind, engine, title, self.path)))
        uid = hashlib.sha1(key.encode()).hexdigest()
        arch = ' '.join(sorted(tags(' '.join((title, summary, impact, clean(extra))))))
        self.db.execute("""INSERT OR REPLACE INTO entries VALUES
            (?,?,?,?,?,?,?,?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))""",
            (uid, kind, engine, arch, regime or self.regime, title, summary, impact, str(self.path), line))


BAD = re.compile(r'\b(dead ends?|did not work|drop(?:ped)?|reject\w*|refut\w*|screened out|wrong|slower|regress\w*|flat|lost|loses?|no (?:gain|win|speedup)|avoid|worse|negative|discard\w*)\b')
FAIL = re.compile(r'\b(fail\w*|error|crash\w*|broken|failure cause)\b')
GOOD = re.compile(r'\b(wins?|worked|won|kept|keep|success\w*|faster|speedup|improv\w*|gains?|proven|accepted|positive)\b')
CLIFF = re.compile(r'\b(cliffs?|thermal|throttl\w*|spills?|vgprs?|compiler (?:bug|limit)|hardware limit|overheat\w*|bar0 (?:limit|stall|saturation))\b')


def classify(text, markdown=False):
    text = re.sub('[_-]', ' ', norm(text))
    if markdown and CLIFF.search(text):
        return 'hardware_cliff'
    if BAD.search(text):
        return 'dead_end'
    if FAIL.search(text):
        return 'dead_end' if markdown else 'failure_cause'
    if GOOD.search(text) or re.search(r'\+\d+(?:\.\d+)?%', text):
        return 'win'


def markdown(out, stream, notes=False):
    forced = out.path.stem.lower() == 'dead_ends'
    section, block, line, bullet = '', [], 0, False
    table_header = None

    def flush():
        if not block:
            return
        text = clean(' '.join(block)).replace('**', '').replace('`', '')
        kind = 'dead_end' if forced else (classify(text, not notes) or classify(section, not notes))
        title = block[0].strip() if not bullet else re.split(r': | — | – | - ', text, 1)[0]
        if len(title) < 8 or title.lower() in ('dead end', 'hardware cliff'):
            title = text
        out.add(line, kind, title, (section + ': ' if bullet and section else '') + text)

    for n, raw in enumerate(stream, 1):
        if raw.strip().startswith('|'):
            if table_header is None:
                if bullet or len(block) > 1:
                    flush()
                block = []
                table_header = n
            elif not re.fullmatch(r'[| :\-\s]+', raw):
                cells = [c.strip() for c in raw.strip().strip('|').split('|')]
                kind = 'dead_end' if forced else (classify(section, True) or classify(raw, True))
                out.add(n, kind, cells[0], ' | '.join(cells), ' | '.join(cells[1:]))
            continue
        table_header = None
        match = re.match(r'^\s*(#{1,6}|[-*+]|\d+[.)])\s+(.+)', raw)
        if match:
            heading = match[1].startswith('#')
            if bullet or len(block) > 1 or (heading and block and (classify(block[0], True) or (forced and line > 1))):
                flush()
            bullet = not heading
            if heading:
                section = match[2].strip()
            line, block = n, [match[2]]
        elif raw.strip() and (block or notes):
            if notes and not raw.startswith((' ', '\t')):
                flush()
                line, block, bullet = n, [], True
            block.append(raw.strip())
    if bullet or len(block) > 1 or (block and (forced or classify(block[0], True))):
        flush()


def tsv(out, stream):
    header = None
    stem = out.path.stem.lower()
    for n, raw in enumerate(stream, 1):
        if not raw.strip() or raw.startswith('# '):
            continue
        cells = next(csv.reader([raw], delimiter='\t'))
        if header is None:
            keys = [norm(c).strip('# ').replace(' ', '_') for c in cells]
            header = keys if set(keys) & set('title idea lever verdict status outcome result cause measurement switches summary experiment impact description reason'.split()) else []
            if header:
                continue
        row = dict(zip(header, cells))
        def pick(names):
            return next((row[k] for k in names.split() if row.get(k)), '')
        text = ' | '.join(filter(None, cells))
        status = pick('verdict status outcome result decision kind')
        if not header:
            if len(cells) >= 3 and norm(cells[2]) in ('result', 'learn', 'keep', 'drop'):
                status = cells[2]
            else:
                status = next((c for c in cells[:4] if classify(c)), '')
        title = pick('title idea lever experiment switches name change optimization spec hypothesis cause')
        if not title:
            title = cells[-1] if not header else pick('summary description reason') or text
        impact = pick('impact gain delta speedup measurement score')
        kind = 'win' if norm(status) in ('pass', 'passed') else classify(status)
        if stem == 'explained':
            kind = 'failure_cause'
        elif 'old30' in row and 'new30' in row:
            try:
                delta = float(row['new30']) - float(row['old30'])
                kind = 'win' if delta > 0 and norm(row.get('same_bits', 'yes')) in ('yes', 'true', '1') else 'dead_end'
                impact = f"old30={row['old30']} new30={row['new30']} delta={delta:+.3f}"
            except ValueError:
                kind = 'failure_cause'
        elif not header and norm(status) in ('result', 'learn'):
            # Hy41 records neutral measurements too; a passing gate is not a win.
            kind = classify(cells[-1])
            if kind == 'win' and not re.match(r'^(kept|win|keep)\b', norm(cells[-1])):
                continue
            if not kind:
                continue
        elif not kind:
            kind = classify(text)
            if not kind and re.fullmatch(r'[+-]?\d+(?:\.\d+)?%?', impact):
                kind = 'win' if float(impact.rstrip('%')) > 0 else 'dead_end'
        out.add(n, kind or 'failure_cause', title, text, impact, row.get('arch_tags', ''))


def playbooks(out, stream):
    raw = stream.read()
    def walk(item, key=''):
        if isinstance(item, list):
            for child in item:
                yield from walk(child)
        elif isinstance(item, dict):
            if any(k in item for k in ('title', 'name', 'summary', 'description', 'idea')):
                yield key, item
            else:
                for name, child in item.items():
                    yield from walk(child, name)
    for key, item in walk(json.loads(raw)):
        title = item.get('title') or item.get('name') or item.get('idea') or key or item.get('summary')
        pos = raw.find(json.dumps(title, ensure_ascii=False))
        line = raw.count('\n', 0, max(0, pos)) + 1
        regimes = item.get('regimes', [item.get('regime', 'both')])
        regime = regimes[0] if len(regimes) == 1 else 'both'
        impact = item.get('impact') or item.get('expected_gain_note') or item.get('expected_gain_ms', '')
        engines = item.get('engines') or [item.get('engine')]
        for engine in engines:
            out.add(line, 'win', title, item, impact, engine=engine, regime=regime)


def harvest(db, args):
    for path, engine, regime in sources(args.sources):
        if not path.is_file():
            continue
        parser = {'.md': markdown, '.tsv': tsv, '.json': playbooks}.get(path.suffix.lower())
        if parser:
            with path.open(encoding='utf-8-sig', errors='replace') as stream:
                parser(Ledger(db, path, engine, regime), stream)


def ingest(db, args):
    root = Path(args.flow_dir).resolve()
    if not root.is_dir():
        raise ValueError(f'not a flow directory: {root}')
    engine = args.engine or infer(root)
    log = Ledger(db, root / 'log.jsonl', engine)
    starts = {}
    if log.path.is_file():
        with log.path.open(encoding='utf-8', errors='replace') as stream:
            for n, raw in enumerate(stream, 1):
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError:
                    print(f'{log.path}:{n}: skipping invalid JSON', file=sys.stderr)
                    continue
                if not isinstance(row, dict):
                    continue
                number = row.get('round', n)
                if row.get('event') == 'start':
                    starts[number] = row
                    continue
                status = next((row[k] for k in ('verdict', 'status', 'outcome', 'result', 'event') if row.get(k)), '')
                kind = classify(status)
                if not kind:
                    continue
                row = {**starts.pop(number, {}), **row}
                title = next((row[k] for k in ('title', 'idea', 'spec', 'name', 'why', 'change') if row.get(k)), '')
                log.add(n, kind, f'Round {number}: {clean(title)}', row,
                        row.get('impact', row.get('gain', row.get('delta', ''))), engine=args.engine or row.get('engine'))
    notes = Ledger(db, root / 'notes.md', engine)
    if notes.path.is_file():
        with notes.path.open(encoding='utf-8', errors='replace') as stream:
            markdown(notes, stream, notes=True)


def tokens(text):
    # Only emit quoted unicode61 words; never interpolate user FTS operators.
    return list(dict.fromkeys(re.findall(r'[^\W_]+', norm(text))))[:64]


def search(db, query, engine=None, kind=None, limit=10, broad=False):
    words = tokens(query)
    if not words:
        return []
    expr = (' OR ' if broad else ' AND ').join(f'"{w}"' for w in words)
    sql = 'SELECT e.* FROM entries_fts JOIN entries e ON e.rowid=entries_fts.rowid WHERE entries_fts MATCH ?'
    params = [expr]
    if engine:
        sql += ' AND e.engine IN (?,?)'
        params.extend([norm(engine), 'shared' if broad else norm(engine)])
    if kind:
        sql += ' AND e.kind=?'
        params.append(kind)
    sql += ' ORDER BY rank LIMIT ?'
    return [dict(row) for row in db.execute(sql, [*params, limit])]


STOP = set('a an the to of on in for with try using use and or is this that we should can test enable optimize'.split())


def check(db, args):
    words = set(tokens(args.idea)) - STOP
    results = {}
    for kind in ('dead_end', 'win'):
        candidates = search(db, ' '.join(sorted(words)), args.engine, kind, 100, broad=True)
        matches = []
        for row in candidates:
            evidence = set(tokens(row['title'])) | set(tokens(row['summary'])) | set(tokens(row['impact']))
            common = words & evidence
            if not common:
                continue
            coverage = len(common) / len(words)
            exact = norm(args.idea) == norm(row['title'])
            row['high_confidence'] = exact or (len(common) >= 2 and coverage >= .8)
            matches.append((coverage, row))
        matches.sort(key=lambda pair: (pair[1]['high_confidence'], pair[0]), reverse=True)
        results[kind] = [row for _, row in matches[:5]]
    blocked = args.strict and not clean(args.override_reason) and any(r['high_confidence'] for r in results['dead_end'])
    if args.json:
        emit({'dead_ends': results['dead_end'], 'wins': results['win'], 'blocked': blocked,
              'override_reason': args.override_reason})
    else:
        for kind, label in [('dead_end', 'WARNING: dead end'), ('win', 'Proven win')]:
            for row in results[kind]:
                print(label, describe(row))
        if blocked:
            print('Blocked: supply --override-reason TEXT to proceed.')
        elif not any(results.values()):
            print('No matches.')
    return 6 if blocked else 0


def brief(db, args):
    groups = {'win': [], 'dead_end': [], 'hardware_cliff': []}
    bucket = norm(args.bucket)
    for row in db.execute('SELECT * FROM entries WHERE engine IN (?,\'shared\') ORDER BY engine=? DESC,updated_at DESC,id',
                          (norm(args.engine), norm(args.engine))):
        arch = row['arch_tags'].split()
        if bucket and bucket not in arch:
            continue
        kind = row['kind']
        if kind == 'failure_cause' and (set(arch) & {'thermal', 'gfx906', 'bar0'} or CLIFF.search(norm(row['summary']))):
            kind = 'hardware_cliff'
        if kind in groups and len(groups[kind]) < args.max_lines:
            groups[kind].append(dict(row))
    # Round-robin allocation keeps small budgets from starving the last category.
    lines = []
    for i in range(max(map(len, groups.values()))):
        for kind, rows in groups.items():
            if i < len(rows) and len(lines) < args.max_lines:
                lines.append((kind, rows[i]))
    if args.json:
        emit([dict(row, section=k) for k, row in lines])
    else:
        for kind, row in lines:
            print(f'[{kind}] {describe(row)}')


def transfer(db, args):
    wanted = tags(args.arch)
    if args.experts and args.experts > 1:
        wanted.add('moe')
    if args.ctx:
        wanted.add('kv')
        if args.ctx >= 1000000:
            wanted.add('1m')
    pools = {}
    for row in db.execute("SELECT * FROM entries WHERE kind IN ('win','dead_end') ORDER BY id"):
        pools.setdefault(row['engine'], []).append(dict(row))
    ranked = []
    for engine, rows in pools.items():
        # Combine feature coverage with prevalence, so a single incidental
        # mention does not make a large, unrelated ledger a close match.
        mentions = Counter(tag for r in rows for tag in r['arch_tags'].split())
        affinity = sum(1 + mentions[t] / len(rows) for t in wanted if mentions[t]) / (2 * max(1, len(wanted)))
        for row in rows:
            overlap = wanted.intersection(row['arch_tags'].split())
            if not overlap:
                continue
            score = 2 * len(overlap) + affinity
            if args.experts and re.search(rf'\b{args.experts}[ -]+experts?\b', norm(row['summary'])):
                score += .5
            if args.ctx and re.search(rf'\b{args.ctx}\b', row['summary']):
                score += .5
            ranked.append(dict(row, score=round(score, 3), matched_tags=sorted(overlap)))
    ranked.sort(key=lambda r: -r['score'])
    counts = Counter()
    selected = []
    for row in ranked:
        counts[row['kind']] += 1
        if counts[row['kind']] <= 10:
            selected.append(row)
    display(selected, args.json)


def describe(row):
    tail = row['impact'] or row['summary']
    if tail == row['title']:
        tail = ''
    return f"{row['engine']}: {row['title'][:140]} {tail[:100]} ({row['source_path']}:{row['source_line']})"


def emit(data):
    print(json.dumps(data, ensure_ascii=False))


def display(rows, as_json):
    if as_json:
        emit(rows)
    else:
        for row in rows:
            print(f"[{row['kind']}] {describe(row)}")
        if not rows:
            print('No matches.')


def positive(value):
    n = int(value)
    if not 1 <= n <= 2147483647:
        raise argparse.ArgumentTypeError('expected a positive 32-bit integer')
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(prog='vj kb', description=__doc__)
    parser.add_argument('--db', default=os.getenv('VJ_KB_DB') or DEFAULT_DB)
    sub = parser.add_subparsers(dest='command', required=True)
    def command(name, help_text, output=True):
        p = sub.add_parser(name, help=help_text)
        p.add_argument('--db', default=argparse.SUPPRESS)
        if output:
            p.add_argument('--json', action='store_true')
        return p
    p = command('harvest', 'index local ledgers', False)
    p.add_argument('--sources', default='default', help='default, JSON or JSON file: [{"engine":"nano","path":"LEARNED.tsv"}] or {"nano":["path",...]}')
    p = command('search', 'search indexed evidence')
    p.add_argument('query')
    p.add_argument('--engine')
    p.add_argument('--kind', choices=KINDS)
    p.add_argument('--limit', type=positive, default=10)
    p = command('check', 'check a proposed idea against past results')
    p.add_argument('idea')
    p.add_argument('--engine')
    p.add_argument('--strict', action='store_true')
    p.add_argument('--override-reason')
    p = command('brief', 'summarize wins, dead ends and cliffs')
    p.add_argument('engine')
    p.add_argument('--bucket')
    p.add_argument('--max-lines', type=positive, default=40)
    p = command('ingest-flow', 'index a climb flow', False)
    p.add_argument('flow_dir')
    p.add_argument('--engine')
    p = command('transfer', 'rank transferable evidence by architecture')
    p.add_argument('--arch', required=True)
    p.add_argument('--experts', type=positive)
    p.add_argument('--ctx', type=positive)
    args = parser.parse_args(argv)
    path = Path(args.db).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        if args.command in ('harvest', 'ingest-flow') or not db.execute("SELECT 1 FROM sqlite_master WHERE name='entries_fts'").fetchone():
            db.executescript(SCHEMA)
        if args.command in ('harvest', 'ingest-flow'):
            with db:
                (harvest if args.command == 'harvest' else ingest)(db, args)
                db.execute("INSERT INTO entries_fts(entries_fts) VALUES('rebuild')")
            for row in db.execute('SELECT engine,kind,count(*) FROM entries GROUP BY engine,kind ORDER BY engine,kind'):
                print(*row, sep='\t')
        elif args.command == 'search':
            display(search(db, args.query, args.engine, args.kind, args.limit), args.json)
        elif args.command == 'check':
            return check(db, args)
        elif args.command == 'brief':
            brief(db, args)
        else:
            transfer(db, args)
    finally:
        db.close()
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, sqlite3.Error, ValueError, csv.Error) as exc:
        sys.exit(f'vj kb: {exc}')
