import json
from pathlib import Path
import pytest


def pytest_addoption(parser):
    parser.addoption('--hy41-live', action='store_true', help='enable one admitted whole-engine check')
    parser.addoption('--candidate-manifest', metavar='PATH', help='pinned live bundle and case')
    parser.addoption('--hy41-timings', metavar='PATH', help='JSON phase timings alongside --junitxml')


def pytest_configure(config):
    for tag in ('offline', 'gpu', 'certify'):
        config.addinivalue_line('markers', tag + ': Hy4.1 sprint ' + tag)
    config.hy41_reports = []


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    live = [i for i in items if any(i.get_closest_marker(m) for m in ('gpu', 'certify'))
            and Path(__file__).parent in i.path.parents]
    if not live or config.option.collectonly:
        return
    if not config.getoption('--hy41-live'):
        if not config.option.markexpr:
            for i in live:
                i.add_marker(pytest.mark.skip(reason='requires --hy41-live'))
            return
        raise pytest.UsageError('selected live checks require --hy41-live')
    if not config.getoption('--candidate-manifest'):
        raise pytest.UsageError('requires --candidate-manifest PATH')
    if len(live) != 1 or getattr(config.option, 'numprocesses', None) or hasattr(config, 'workerinput'):
        raise pytest.UsageError('one serial live case only')


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    result = (yield).get_result()
    item.config.hy41_reports.append(dict(test=item.nodeid, phase=call.when,
                                         seconds=result.duration, outcome=result.outcome))


def pytest_sessionfinish(session):
    path = session.config.getoption('--hy41-timings')
    if path:
        Path(path).write_text(json.dumps(session.config.hy41_reports, indent=2) + '\n')
