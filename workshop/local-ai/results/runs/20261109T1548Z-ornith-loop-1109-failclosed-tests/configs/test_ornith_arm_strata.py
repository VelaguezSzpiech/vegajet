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
            env = {**os.environ, 'ROOT': d, 'CONFIG_FILE': str(profile), 'CONFIG_ONLY': '1', 'T': '6', 'DPM_POLICY': 'high',
                   'STRATA_Q36_DTIME': '1', 'STRATA_Q36_PROFILE_DECODE_ONLY': '1',
                   'STRATA_Q36_PROFILE_OUT': str(root / 'counts.bin'),
                   'STRATA_Q36_PACK_STREAM': '0', 'STRATA_Q36_BORROW_STAGING': '1'}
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
            self.assertEqual(settings['dpm_policy'], 'high')
            self.assertEqual(settings['container_env']['STRATA_Q36_DTIME'], '1')
            self.assertEqual(settings['container_env']['STRATA_Q36_PROFILE_DECODE_ONLY'], '1')
            self.assertEqual(settings['container_env']['STRATA_Q36_PACK_STREAM'], '0')
            self.assertEqual(settings['container_env']['STRATA_Q36_BORROW_STAGING'], '1')
            self.assertEqual(settings['container_env']['STRATA_Q36_PROFILE_OUT'], '/profile-out/counts.bin')
            self.assertTrue(settings['instrumentation'])
            self.assertIn(str(root) + ':/profile-out:rw', settings['extra_mounts'])
            env.update(STRATA_Q36_PACK='1', STRATA_Q36_PACK_FILE=str(root / 'pack' / 'model.q36pack'))
            result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000'], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            settings = json.loads((root / 'run/ornith-arm-strata-unit-60000/launch-settings.json').read_text())
            self.assertEqual(settings['container_env']['STRATA_Q36_PACK'], '1')
            self.assertEqual(settings['container_env']['STRATA_Q36_PACK_FILE'], '/pack/model.q36pack')
            self.assertNotIn('STRATA_Q36_SPLIT', settings['container_env'])
            self.assertIn(str(root / 'pack') + ':/pack:rw', settings['extra_mounts'])

            (root / 'serve').mkdir()
            (root / 'serve/server.py').touch()
            tokenizer = root / 'tokenizer'
            tokenizer.mkdir()
            (tokenizer / 'vocab.json').write_text('{}')
            (tokenizer / 'tokenizer.json').write_text('{}')
            env.update(STRATA_SOURCE=d, TOKENIZER_DIR=str(tokenizer), STRATA_PYTHON='/bin/true')
            result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000'], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            settings = json.loads((root / 'run/ornith-arm-strata-unit-60000/launch-settings.json').read_text())
            self.assertEqual(settings['wrapper_mode'], 'host')
            self.assertEqual(settings['engine_config']['tokenizer'], str(tokenizer))
            self.assertEqual(settings['engine_config']['arch'], 'qwen35moe')
            self.assertTrue(settings['engine_config']['exe'].endswith('/engine-launch.sh'))
            self.assertEqual(settings['requested_image'], 'xxdoman/llama-mi50-rocm7.2:v5')
            (root / 'run/ornith-arm-strata-unit-60000/strata.log').write_text('prior run')
            env['CONFIG_ONLY'] = '0'
            result = subprocess.run(['bash', str(SCRIPT), 'unit', '60000'], env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('existing run artifact', result.stderr)

    def test_port_check_refuses_occupied_port(self):
        code = SCRIPT.read_text().split("<<'PYPORT'", 1)[1].split('\n', 1)[1].split('\nPYPORT', 1)[0]
        with patch('socket.socket') as factory, patch('sys.argv', ['port-check', '8101']):
            factory.return_value.__enter__.return_value.bind.side_effect = OSError('address already in use')
            with self.assertRaises(OSError):
                exec(code, {})
            factory.return_value.__enter__.return_value.bind.assert_called_once_with(('127.0.0.1', 8101))
            import socket
            factory.return_value.__enter__.return_value.setsockopt.assert_called_once_with(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    def test_real_port_probe_allows_time_wait_and_rejects_live_listener(self):
        import socket
        import sys
        code = SCRIPT.read_text().split("<<'PYPORT'", 1)[1].split('\n', 1)[1].split('\nPYPORT', 1)[0]
        try:
            listener = socket.socket()
        except PermissionError:
            self.skipTest('sandbox forbids real sockets; run this regression on the host')
        with listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
            listener.listen(1)
            with patch.object(sys, 'argv', ['probe', str(port)]):
                with self.assertRaises(OSError):
                    exec(code, {})
            with socket.create_connection(('127.0.0.1', port)) as client:
                accepted, _ = listener.accept()
                # Server closes first, making the server endpoint enter TIME_WAIT.
                accepted.shutdown(socket.SHUT_WR)
                self.assertEqual(client.recv(1), b'')
                client.shutdown(socket.SHUT_WR)
                self.assertEqual(accepted.recv(1), b'')
                accepted.close()
        with patch.object(sys, 'argv', ['probe', str(port)]):
            exec(code, {})

    def test_host_engine_shim_preserves_stdin_without_tty(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            shim = root / 'engine-launch.sh'
            source = SCRIPT.read_text().split("<<'PYLAUNCH'", 1)[1].split('\n', 1)[1].split('\nPYLAUNCH', 1)[0]
            command = [__import__('sys').executable, '-c', source, str(shim),
                       'unit', '44g', '$AI_MODELS/test.gguf', d, 'sha256:fixture',
                       '-e', 'STRATA_Q36_DTIME=1', '--', '-v', '/candidate:/opt/strata/engine/strata:ro']
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            text = shim.read_text()
            self.assertIn('docker run -i --rm', text)
            self.assertNotIn(' -t ', text)
            self.assertIn('"$@"', text)
            self.assertIn('--entrypoint /opt/strata/engine/strata sha256:fixture', text)

    def test_native_log_is_read_from_wrapper_log_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'strata.log').write_text('strata-q36: context 73728 cells, prompt chunk 512\n')
            source = SCRIPT.read_text()
            function = source[source.index('capture_logs () {'):source.index('cleanup () {')]
            result = subprocess.run(['bash', '-c',
                'WORK="$1"; NAME=unit; sudo() { echo wrapper; }; ' + function + 'capture_logs', 'test', d],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('73728 cells', (root / 'engine.log').read_text())
            self.assertEqual((root / 'container.log').read_text(), 'wrapper\n')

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

    def call_stream(self, usage, finish="stop"):
        source = SCRIPT.read_text().split('import json, sys, time, urllib.request, pathlib\n', 1)[1]
        source = 'import json, sys, time, urllib.request, pathlib\n' + source.split('msgs = [{', 1)[0]
        # Execute the actual request/counting function, supplying synthetic SSE events.
        source = source[source.index('def call(messages):'):]
        events = [{'choices': [{'delta': {'content': 'many characters'}, 'finish_reason': finish}]}]
        if usage is not None:
            events.append({'usage': usage, 'timings': {'predicted_ms': 123, 'cache_n': 17}, 'choices': []})
        wire = ''.join('data: ' + json.dumps(e) + '\n\n' for e in events) + 'data: [DONE]\n'
        namespace = {'json': json, 'time': __import__('time'), 'urllib': __import__('urllib.request'),
                     'url': 'http://localhost/', 'maxtok': 20}
        exec(source, namespace)
        with patch('urllib.request.urlopen', return_value=io.BytesIO(wire.encode())) as request:
            result = namespace['call']([])
            self.assertEqual(request.call_args.args[0].get_header('Authorization'), 'Bearer 0')
            return result

    def test_readiness_uses_configured_bearer_key(self):
        self.assertIn('curl -sf -H "Authorization: Bearer 0" "http://127.0.0.1:$PORT/v1/models"', SCRIPT.read_text())

    def test_failed_dpm_high_readback_restores_before_refusal(self):
        source = SCRIPT.read_text()
        block = source[source.index('dpm_apply_policy ||'):source.index('sudo -n docker rm', source.index('dpm_apply_policy ||'))]
        for readback, status in [('auto', 2), ('high', 0)]:
            command = ('DPM_POLICY=high; dpm_apply_policy() { return 0; }; '
                       'gpu_dpm_get() { echo ' + readback + '; }; '
                       'dpm_restore() { echo RESTORED; }; die() { echo REFUSED; exit 2; }; '
                       + block + 'echo CONTINUED')
            result = subprocess.run(['bash', '-c', command], capture_output=True, text=True)
            self.assertEqual(result.returncode, status)
            if status:
                self.assertIn('RESTORED', result.stdout)
                self.assertNotIn('CONTINUED', result.stdout)
            else:
                self.assertNotIn('RESTORED', result.stdout)
                self.assertIn('CONTINUED', result.stdout)

    def test_client_saves_partial_then_stops_after_failed_response(self):
        import sys
        source = 'import json, sys, time, urllib.request, pathlib\n' + SCRIPT.read_text().split(
            'import json, sys, time, urllib.request, pathlib\n', 1)[1].split('\nPY\n', 1)[0]
        variants = [
            [{'choices': [{'delta': {'content': 'partial'}, 'finish_reason': None}]},
             {'error': {'message': 'engine failed'}}],
            [{'choices': [{'delta': {'content': 'partial'}, 'finish_reason': None}]}],
            [{'choices': [{'delta': {'content': ''}, 'finish_reason': 'stop'}]}],
        ]
        for events in variants:
            with self.subTest(events=events), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                (root / 'depth-10.txt').write_text('fixture')
                (root / 'turns.json').write_text('{"turns": ["second", "third"]}')
                work = root / 'work'; work.mkdir()
                wire = ''.join('data: ' + json.dumps(e) + '\n\n' for e in events) + 'data: [DONE]\n'
                with patch.object(sys, 'argv', ['client', '8101', d, '10', str(work), '20']), \
                     patch('urllib.request.urlopen', return_value=io.BytesIO(wire.encode())) as request, \
                     patch('builtins.print'):
                    with self.assertRaises(SystemExit) as stopped:
                        exec(source, {})
                    self.assertEqual(stopped.exception.code, 5)
                    self.assertEqual(request.call_count, 1)
                evidence = json.loads((work / 'turns.json').read_text())
                self.assertEqual(len(evidence), 1)
                self.assertTrue(evidence[0]['fatal_response'])
                self.assertEqual(evidence[0]['measurement_status'], 'UNGATED')
                self.assertTrue((work / 'R1.txt').exists())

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
        self.assertEqual(result['server_usage'], {'completion_tokens': 3, 'prompt_tokens': 60000})
        self.assertEqual(result['server_timings'], {'predicted_ms': 123, 'cache_n': 17})
        self.assertEqual(result['decode_timing_source'], 'stream_content_estimate')

    def test_length_is_ungated_diagnostic_and_can_continue(self):
        result = self.call_stream({'completion_tokens': 3, 'prompt_tokens': 60000}, finish='length')
        self.assertEqual(result['measurement_status'], 'UNGATED')
        self.assertFalse(result['fatal_response'])
        self.assertIn('diagnostic continuation only', result['quality_note'])

    def test_zero_completion_count_preserved(self):
        result = self.call_stream({'completion_tokens': 0, 'prompt_tokens': 60000})
        self.assertEqual(result['completion_tokens'], 0)
        self.assertIsNone(result['decode_tps'])


if __name__ == '__main__':
    unittest.main()
