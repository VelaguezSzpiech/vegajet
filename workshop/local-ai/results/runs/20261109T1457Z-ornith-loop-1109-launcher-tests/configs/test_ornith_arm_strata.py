#!/usr/bin/env python3
"""CPU-only launcher contract checks. Never starts docker or an engine."""
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name('ornith-arm-strata.sh').resolve()


class LauncherTests(unittest.TestCase):
    def test_profile_config_and_environment_override(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'scripts').mkdir()
            (root / 'scripts/gpu-common.sh').write_text('gpu_preflight() { exit 99; }\n')
            prompts = root / 'results/prompts'
            prompts.mkdir(parents=True)
            (prompts / 'depth-60000.txt').write_text('fixture')
            (prompts / 'turns.json').write_text('{"turns": []}')
            model = root / 'test.gguf'
            model.write_bytes(b'fixture')
            Path(str(model) + '.ok').touch()
            profile = root / 'profile.json'
            profile.write_text(json.dumps(dict(model_host=str(model), threads=4,
                max_context=65536, mtp=0, expert_slots=9, engine_bin='/bin/true')))
            env = {**os.environ, 'ROOT': d, 'CONFIG_FILE': str(profile), 'CONFIG_ONLY': '1', 'T': '6',
                   'STRATA_Q36_DTIME': '1', 'STRATA_Q36_PROFILE_DECODE_ONLY': '1',
                   'STRATA_Q36_PROFILE_OUT': str(root / 'counts.bin')}
            result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000'], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            config = json.loads((root / 'run/ornith-arm-strata-unit-60000/strata-config.json').read_text())
            args = config['args']
            for key, value in [('--cpu-threads', '6'), ('--mtp', '0'),
                               ('--max-context', '65536'), ('--expert-slots', '9')]:
                self.assertEqual(args[args.index(key) + 1], value)
            self.assertEqual(args[args.index('--model') + 1], '/selected-model/test.gguf')
            settings = json.loads((root / 'run/ornith-arm-strata-unit-60000/launch-settings.json').read_text())
            self.assertEqual(settings['memory_limit'], '44g')
            self.assertEqual(settings['container_env']['STRATA_Q36_DTIME'], '1')
            self.assertEqual(settings['container_env']['STRATA_Q36_PROFILE_DECODE_ONLY'], '1')
            self.assertEqual(settings['container_env']['STRATA_Q36_PROFILE_OUT'], '/profile-out/counts.bin')
            self.assertTrue(settings['instrumentation'])
            self.assertIn(str(root) + ':/profile-out:rw', settings['extra_mounts'])

    def test_dry_run_rejects_duplicate_controlled_flags(self):
        result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000', '--mtp', '2'],
                                env={**os.environ, 'DRY_RUN': '1'}, capture_output=True)
        self.assertEqual(result.returncode, 2)

    def test_split_requires_explicit_safe_ram_tier(self):
        env = {**os.environ, 'DRY_RUN': '1', 'SPLIT': '1', 'MEMORY_LIMIT': '44g'}
        env.pop('STRATA_Q36_RAM_GB', None)
        result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000'], env=env, capture_output=True)
        self.assertEqual(result.returncode, 2)
        env['STRATA_Q36_RAM_GB'] = '50'
        result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000'], env=env, capture_output=True)
        self.assertEqual(result.returncode, 2)
        env['STRATA_Q36_RAM_GB'] = '30'
        result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000'], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('CACHE_MB=512', result.stdout)

    def call_stream(self, usage):
        source = SCRIPT.read_text().split('import json, sys, time, urllib.request, pathlib\n', 1)[1]
        source = 'import json, sys, time, urllib.request, pathlib\n' + source.split('msgs = [{', 1)[0]
        # Execute the actual request/counting function, supplying synthetic SSE events.
        source = source[source.index('def call(messages):'):]
        events = [{'choices': [{'delta': {'content': 'many characters'}, 'finish_reason': 'stop'}]}]
        if usage is not None:
            events.append({'usage': usage, 'choices': []})
        wire = ''.join('data: ' + json.dumps(e) + '\n\n' for e in events) + 'data: [DONE]\n'
        namespace = {'json': json, 'time': __import__('time'), 'urllib': __import__('urllib.request'),
                     'url': 'http://localhost/', 'maxtok': 20}
        exec(source, namespace)
        with patch('urllib.request.urlopen', return_value=io.BytesIO(wire.encode())):
            return namespace['call']([])

    def test_missing_usage_never_counts_characters(self):
        result = self.call_stream(None)
        self.assertIsNone(result['completion_tokens'])
        self.assertIsNone(result['decode_tps'])
        self.assertIsNone(result['effective_tps'])
        self.assertEqual(result['measurement_status'], 'UNGATED')

    def test_server_token_count_used(self):
        result = self.call_stream({'completion_tokens': 3, 'prompt_tokens': 60000})
        self.assertEqual(result['completion_tokens'], 3)
        self.assertEqual(result['prompt_tokens'], 60000)
        self.assertEqual(result['token_count_source'], 'server_usage')

    def test_zero_completion_count_preserved(self):
        result = self.call_stream({'completion_tokens': 0, 'prompt_tokens': 60000})
        self.assertEqual(result['completion_tokens'], 0)
        self.assertIsNone(result['decode_tps'])


if __name__ == '__main__':
    unittest.main()
