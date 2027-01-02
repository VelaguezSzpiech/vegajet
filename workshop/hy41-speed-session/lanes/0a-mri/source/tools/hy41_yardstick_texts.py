#!/usr/bin/env python3
"""The four tool texts of the yardstick over several texts (decision of 2026-12-26, for new series only; fixed before their first decoding).
Rule: the pool below in the order of sha256(SEED + name); text i takes tools 3i, 3i+1, 3i+2, written as the chat template of the model writes them, one JSON line each;
130 tokens from the name of its first tool. No text is exchanged afterwards. The texts do NOT start with the 42 tokens every tool prompt shares: with them the first ties
(and the nudges on them) would be the same in all four, and exchanging prefill and nudges within each text on its own would not be allowed.
Run: PYTHON_WITH_TOKENIZERS hy41_yardstick_texts.py TOKENIZER_JSON GOLDEN_PROMPTS_JSONL OUTDIR [check]"""
import array, hashlib, json, os, sys
SEED = 'hy41-yardstick-20261226'; N = 130; TEXTS = 4; EACH = 3
S, I, B, F = 'string', 'integer', 'boolean', 'number'
POOL = [
    ('book_train_ticket', 'Reserve a seat on a long distance train.', dict(origin=S, destination=S, departure=S, first_class=B), ['origin', 'destination']),
    ('convert_currency', 'Convert an amount between two currencies at the rate of a given day.', dict(amount=F, source=S, target=S, day=S), ['amount', 'source', 'target']),
    ('resize_image', 'Scale a picture to a new width and height.', dict(path=S, width=I, height=I, keep_ratio=B), ['path', 'width']),
    ('query_database', 'Run a read-only SQL statement and return the rows.', dict(statement=S, limit=I, timeout_seconds=F), ['statement']),
    ('send_invoice', 'Mail an invoice to a customer.', dict(customer_id=S, total=F, due_in_days=I, reminder=B), ['customer_id', 'total']),
    ('translate_document', 'Translate a document and keep its layout.', dict(document=S, language=S, formal=B), ['document', 'language']),
    ('measure_soil_moisture', 'Read the moisture sensor of a field.', dict(field=S, depth_cm=I, average_over_minutes=I), ['field']),
    ('schedule_backup', 'Plan a backup of a volume.', dict(volume=S, hour=I, compress=B, keep_copies=I), ['volume', 'hour']),
    ('find_recipe', 'Look for a dish that uses the given ingredients.', dict(ingredients=S, servings=I, vegetarian=B), ['ingredients']),
    ('track_parcel', 'Show where a parcel is right now.', dict(tracking_number=S, carrier=S, history=B), ['tracking_number']),
    ('plot_histogram', 'Draw a histogram of a column of numbers.', dict(column=S, bins=I, logarithmic=B, title=S), ['column']),
    ('compile_firmware', 'Build the firmware of a board with a chosen toolchain.', dict(board=S, toolchain=S, optimise=I, debug=B), ['board']),
    ('water_plants', 'Open a garden valve for some minutes.', dict(valve=I, minutes=F, only_if_dry=B), ['valve', 'minutes']),
    ('lookup_patent', 'Fetch the abstract of a patent by its number.', dict(number=S, office=S, include_claims=B), ['number']),
    ('transpose_melody', 'Shift a melody by a number of semitones.', dict(notes=S, semitones=I, instrument=S), ['notes', 'semitones']),
    ('estimate_tax', 'Work out the income tax for one year.', dict(income=F, year=I, married=B, region=S), ['income', 'year']),
    ('list_open_ports', 'Scan the own machine for listening services.', dict(protocol=S, lowest=I, highest=I), []),
    ('reserve_meeting_room', 'Block a room for a meeting.', dict(room=S, start=S, duration_minutes=I, projector=B), ['room', 'start']),
    ('classify_rock', 'Name a rock sample from its density and hardness.', dict(density=F, hardness=F, colour=S), ['density', 'hardness']),
    ('merge_branches', 'Merge one git branch into another.', dict(source_branch=S, target_branch=S, squash=B, message=S), ['source_branch', 'target_branch']),
    ('predict_tide', 'Give the next high and low water of a harbour.', dict(harbour=S, date=S, metres=B), ['harbour']),
    ('charge_vehicle', 'Start charging an electric car up to a level.', dict(vehicle=S, level_percent=I, cheapest_hours=B), ['vehicle']),
    ('summarise_lecture', 'Write a short summary of a recorded lecture.', dict(recording=S, sentences=I, audience=S), ['recording']),
    ('calibrate_telescope', 'Align the mount of a telescope on two stars.', dict(first_star=S, second_star=S, exposure_ms=I), ['first_star', 'second_star']),
]
line = lambda t: json.dumps({'name': t[0], 'description': t[1], 'parameters': {'type': 'object', 'properties': {k: {'type': v} for k, v in t[2].items()}, 'required': t[3]}}, ensure_ascii=False)
def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[1]); enc = lambda s: tok.encode(s, add_special_tokens=False).ids; out = sys.argv[3]; check = sys.argv[4:] == ['check']
    gold = [json.loads(l) for l in open(sys.argv[2], encoding='utf-8')]; bad = [g['name'] for g in gold if enc(g['prompt']) != g['ids']]
    if bad: sys.exit('tokenizer differs from the reference prompts: ' + ', '.join(bad))
    order = sorted(POOL, key=lambda t: hashlib.sha256((SEED + t[0]).encode()).hexdigest()); table = []
    for i in range(TEXTS):
        tools = order[EACH * i:EACH * (i + 1)]; text = '\n'.join(map(line, tools))[len('{"name": "'):]; ids = enc(text)
        if len(ids) < N: sys.exit('text %d has only %d tokens' % (i + 1, len(ids)))
        raw = array.array('i', ids[:N]).tobytes(); name = 'yard%d.i32' % (i + 1); f = os.path.join(out, name)
        if check:
            if open(f, 'rb').read() != raw: sys.exit(name + ' is not what the rule gives')
        else: open(f, 'wb').write(raw)
        table.append('%s  %s  %s' % (hashlib.sha256(raw).hexdigest(), name, ' '.join(t[0] for t in tools))); print(name, tok.decode(ids[:N])[:110].replace('\n', ' '), '...')
    old = list(array.array('i', open(os.path.join(os.path.dirname(sys.argv[2]), 'tool.i32'), 'rb').read())); T = [list(array.array('i', open(os.path.join(out, 'yard%d.i32' % (i + 1)), 'rb').read())) for i in range(TEXTS)] + [old]
    if len({t[0] for t in T}) != len(T): sys.exit('two texts start with the same token')
    want = 'seed %s, %d tokens, pool %s\n' % (SEED, N, hashlib.sha256(repr(POOL).encode()).hexdigest()) + '\n'.join(table) + '\n'; f = os.path.join(out, 'TEXTS')
    if check: print('CHECK', 'ok' if open(f).read() == want else sys.exit('TEXTS differs'))
    else: open(f, 'w').write(want)
    print(want, end=''); print('reference prompts encoded alike: %d of %d' % (len(gold), len(gold)))
main()
