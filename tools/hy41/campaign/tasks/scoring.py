# SPDX-License-Identifier: AGPL-3.0-only
"""Alternate bracket replicates within each task. Resample task IDs as whole units."""
from collections import defaultdict
import random
import statistics
from common import paired, require


def rate(solved, elapsed):
    return 3600*solved/elapsed


def compare(rows, comparison, split, blocks, cold=False):
    require(blocks in ((1,) if cold else (3,5)) and comparison in paired.PAIRS, 'invalid paired summary')
    by_id = defaultdict(list)
    for row in rows:
        by_id[row['id']].append(row)
    require(len(by_id)==60, 'incomplete task cohort')
    a, b = paired.PAIRS[comparison]
    cells = {}
    for task, group in sorted(by_id.items()):
        require(len(group)==blocks*(2 if cold else 3) and all(x['cold'] is cold
                  and x['split']==split and x['comparison']==comparison
                  and x['kind']==group[0]['kind'] for x in group), 'wrong task bracket')
        record = {}
        for arm in (a,b):
            values = []
            for block in range(blocks):
                subset = [r for r in group if r['arm']==arm and r['block']==block]
                require(len(subset) in ((1,) if cold else (1,2)), 'empty task arm')
                values.append((statistics.mean(int(r['solved']) for r in subset),
                               statistics.mean(r['end_to_end_s'] for r in subset)))
            record[arm] = tuple(map(statistics.mean, zip(*values)))
        cells[task] = (group[0]['kind'], *record[a], *record[b])
    report = {}
    for name, members in (('all', None), ('coding', ('fix','feature')), ('tool',('tool',))):
        values = [data[1:] for data in cells.values() if members is None or data[0] in members]
        n = len(values)
        require(n == {'all':60,'coding':24,'tool':12}[name], 'cohort count mismatch')
        wins_a, wall_a, wins_b, wall_b = map(sum,zip(*values))
        rng = random.Random(1229)
        solve, speeds = [], []
        for _ in range(10000):
            sa,ta,sb,tb = map(sum,zip(*rng.choices(values,k=n)))
            solve.append((sb-sa)/n)
            speeds.append(rate(sb,tb)-rate(sa,ta))
        solve.sort()
        speeds.sort()
        report[name] = dict(n=n, solved_per_hour={a:rate(wins_a,wall_a), b:rate(wins_b,wall_b)},
                  delta_per_hour=rate(wins_b,wall_b)-rate(wins_a,wall_a),
                  delta_per_hour_ci95=[speeds[249],speeds[9749]], solve_delta=(wins_b-wins_a)/n,
                  solve_delta_ci95=[solve[249],solve[9749]], bootstrap_draws=10000)
    return report


def pilot_eligible(report):
    """This validates a named finalist for a new investigation, never a deployment."""
    if (report['comparison'] not in paired.PAIRS or report['split']!='pilot'
            or report['blocks'] != 5 or report['missing'] or report['drift']
            or report['cold'] or report['count']!=900 or report['regraded']!=900
            or not report['ordered_inputs'] or not report['parity_checks']
            or report['statuses'].get('timeout') or report['statuses'].get('transport') or report.get('transport_errors')
            or report.get('worker_timeouts') or not report['input_collections']
            or any(t['status'] not in ('COLLECTED','OBSERVATION_ONLY') for t in report['input_collections'])):
        return False
    comparison = report['comparison']
    if comparison in ('T01-direct','T01-route','T02','T04') and not report['intact_brackets']:
        return False
    effort = report['paired_end_to_end']
    if comparison in ('T01-direct','T01-route'):
        return (effort['all']['solve_delta_ci95'][0] >= 0 and
                effort['all']['delta_per_hour_ci95'][0] > 0 and
                effort['coding']['solve_delta_ci95'][0] >= 0)
    if comparison == 'T04':
        timing = report['paired'].get('tokenizer_speedup')
        return bool(timing and report['paired']['prompt_parity'] and
                    timing['ci95'][0] > 1 and timing['median'] >= 1.01)
    if comparison == 'Q08':
        return effort['all']['solve_delta_ci95'][0] > 0
    return comparison == 'T02' and effort['tool']['solve_delta_ci95'][0] > 0
