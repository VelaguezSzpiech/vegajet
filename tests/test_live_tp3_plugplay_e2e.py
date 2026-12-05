#!/usr/bin/env python3
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import unittest

spec = importlib.util.spec_from_file_location('live', Path(__file__).resolve().parents[1] / 'tools/live_tp3_plugplay_e2e.py')
live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(live)

class Handler(BaseHTTPRequestHandler):
    broken = False
    def log_message(self, *args): pass
    def do_GET(self):
        data = json.dumps({'object': 'list', 'data': [{'id': 'fake'}]}).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['stream'] and body['max_tokens'] == 64 and body['temperature'] == 0
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
        if self.path.endswith('completions'):
            events = ['data: {"object":"chat.completion.chunk","choices":[{"delta":{"content":"hello"},"finish_reason":null}]}', 'data: {"object":"chat.completion.chunk","choices":[],"usage":{"completion_tokens":2}}', 'data: [DONE]']
        else:
            events = ['event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"hello"}}', 'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":2}}', 'event: message_stop\ndata: {"type":"message_stop"}']
        if self.broken: events.pop()
        self.wfile.write(('\n\n'.join(events)+'\n\n').encode())

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.thread.start()
        cls.port = cls.server.server_port
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()
    def test_streams(self):
        self.assertEqual(live.get_models(self.port, 2)['data'][0]['id'], 'fake')
        for path in ('/v1/chat/completions', '/v1/messages'):
            result = live.stream_request(self.port, path, 'fake', 'prompt', 2)
            self.assertEqual(result['text'], 'hello'); self.assertEqual(result['tokens'], 2)
            self.assertGreaterEqual(result['ttft_ms'], 0); self.assertGreater(result['tok_s'], 0)
    def test_truncated_stream(self):
        Handler.broken = True
        try:
            for path in ('/v1/chat/completions', '/v1/messages'):
                with self.assertRaises(ValueError): live.stream_request(self.port, path, 'fake', 'prompt', 2)
        finally: Handler.broken = False
    def test_diff_and_ras(self):
        self.assertIsNone(live.first_diff('abc', 'abc'))
        self.assertEqual(live.first_diff('abc', 'abd'), 2)
        self.assertEqual(live.first_diff('ab', 'abc'), 2)
        self.assertEqual(live.parse_ras('ue: 2\nce: 8\nde: 3\n'), {'ue': 2, 'ce': 8, 'de': 3})

if __name__ == '__main__': unittest.main()
