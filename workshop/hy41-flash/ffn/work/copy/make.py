#!/usr/bin/env python3
"""Two prompts whose answer repeats text of the prompt, in the model's chat form. Same template, tokenizer and file form as the golden cases (hy41_chat_cases.py).  python3 -B make.py
Both without reasoning (reasoning_effort no_think, a form of the golden prompts), so that the 300 new tokens are the answer itself. Written before any output of the model was seen. The change to the file lies at about a third of it, inside the 300 tokens."""
import json, os, struct, subprocess, sys
sys.path.insert(0, '/srv/dev/projects/hy41-flash/ref/src/tools'); from hy41_chat_cases import *
D = '/srv/dev-bulk/builds/hy41/ref/tencent/'; PY = '/srv/dev/opt/faster-whisper/bin/python3'
FILE = '''import csv
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class Reading:
    station: str
    day: str
    celsius: float


def load_readings(path: Path) -> list[Reading]:
    """Read one CSV file and skip rows without a temperature."""
    readings = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["celsius"]:
                log.warning("no temperature for %s on %s", row["station"], row["day"])
                continue
            readings.append(Reading(row["station"], row["day"], float(row["celsius"])))
    return readings


def mean_by_station(readings: list[Reading]) -> dict[str, float]:
    """Average temperature of every station."""
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for reading in readings:
        totals[reading.station] = totals.get(reading.station, 0.0) + reading.celsius
        counts[reading.station] = counts.get(reading.station, 0) + 1
    return {name: totals[name] / counts[name] for name in totals}


def write_report(means: dict[str, float], path: Path) -> None:
    """Write the averages, warmest station first."""
    ordered = sorted(means.items(), key=lambda item: item[1], reverse=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["station", "mean_celsius"])
        for name, value in ordered:
            writer.writerow([name, f"{value:.1f}"])
'''
edit = [U('Here is the file stations.py:\n\n```python\n' + FILE + '```\n\nIn load_readings, also skip rows without a station, with a warning of their own. Return the complete file with this change and nothing else.')]
GET = fn('get_order', 'Get one order by its number.', {'order_id': {'type': 'string'}}, ['order_id'])
PUT = fn('update_order', 'Replace an order with the given JSON object. The complete object is required.', {'order_id': {'type': 'string'}, 'order': {'type': 'string', 'description': 'The complete order as JSON'}}, ['order_id', 'order'])
def order(i, name, city, items, status='open'):
    return json.dumps({'order_id': i, 'status': status, 'customer': {'name': name, 'city': city, 'country': 'DE'}, 'items': [{'sku': s, 'title': t, 'quantity': q, 'unit_price': p, 'currency': 'EUR'} for s, t, q, p in items], 'shipping': {'method': 'standard', 'carrier': 'DHL', 'tracking': None}})
a = ('A-1041', 'Example Customer One', 'Kassel', [('KB-220', 'Keyboard, wired', 2, 39.9), ('MS-114', 'Mouse, wired', 2, 14.5)])
b = ('A-1042', 'Example Customer Two', 'Bremen', [('MN-270', 'Monitor 27 inch', 1, 219.0), ('CB-018', 'Cable HDMI 2 m', 3, 7.9)])
c = ('A-1043', 'Example Customer Three', 'Erfurt', [('KB-220', 'Keyboard, wired', 1, 39.9), ('HD-310', 'Headset, wired', 4, 49.0)])
loop = [S('You manage orders. Use the tools. Change only what the user asks for.'), U('Set the status of the orders A-1041, A-1042 and A-1043 to "shipped". Read each order first, then write it back completely.')]
for n, o in enumerate((a, b, c)):
    loop += [A('', [call(f'r{n}', 'get_order', {'order_id': o[0]})]), T(f'r{n}', order(*o))]
    if n == 0: loop += [A('', [call(f'w{n}', 'update_order', {'order_id': o[0], 'order': order(*o, status='shipped')})]), T(f'w{n}', '{"ok": true}')]
# order 1 is written back; 2 and 3 have been read, the model has to write them
tm = environment().from_string(open(D + 'chat_template.jinja', encoding='utf-8').read())
P = {'copyedit': (edit, None), 'toolloop': (loop, [GET, PUT])}
text = [tm.render(messages=m, tools=t, add_generation_prompt=True, reasoning_effort='no_think') for m, t in P.values()]
ids = json.loads(subprocess.run([PY, '-I', '-c', TOK_CODE, D + 'tokenizer.json'], input=json.dumps(text + [FILE]), capture_output=True, text=True, check=True).stdout)
with open('prompts.jsonl', 'w', encoding='utf-8') as f:
    for (n, (m, t)), s, i in zip(P.items(), text, ids):
        open(n + '.i32', 'wb').write(struct.pack('<%di' % len(i), *i)); f.write(json.dumps({'name': n, 'messages': m, 'tools': t, 'add_generation_prompt': True, 'kwargs': {'reasoning_effort': 'no_think'}, 'prompt': s, 'ids': i}, ensure_ascii=False) + '\n')
        print(n, len(i), 'tokens; prompt + 300 =', len(i) + 300)
print('the file alone', len(ids[-1]), 'tokens'); print(text[1][-900:])
