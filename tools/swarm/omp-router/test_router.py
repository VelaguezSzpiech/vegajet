import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import router


class RoutingTests(unittest.TestCase):
    def test_identity_rejects_wrong_model_and_context(self):
        r = router.Router()
        with patch.object(router, 'get_json', return_value={'data': [{'id': 'flash-next-coder'}]}):
            with self.assertRaisesRegex(router.RouterError, 'not requested model'):
                r.identity('flash-next-ud-iq3xxs')
        with patch.object(router, 'get_json', return_value={'data': [{'id': 'ornith-122b', 'meta': {'n_ctx': 32768}}]}):
            with self.assertRaisesRegex(router.RouterError, 'below catalog'):
                r.identity('ornith-122b')

    def test_busy_and_queued_requests_refuse_switch(self):
        r = router.Router()
        with patch.object(router, 'get_json', return_value=[{'is_processing': True}]):
            with self.assertRaisesRegex(router.RouterError, 'busy'):
                r.idle(8080)
        with patch.object(router, 'get_json', side_effect=[[{'is_processing': False}], {'activity': {'in_flight': 1}}]):
            with self.assertRaisesRegex(router.RouterError, 'queued'):
                r.idle(8080)

    def test_unmanaged_listener_is_not_stopped(self):
        r = router.Router()
        with patch.object(r, 'safety'), patch.object(r, 'active', return_value=set()), \
                patch.object(router, 'listening', return_value=True), patch.object(router, 'systemctl') as ctl:
            with self.assertRaisesRegex(router.RouterError, 'Unmanaged'):
                r.ensure('ornith-122b')
            ctl.assert_not_called()

    def test_start_failure_does_not_fallback(self):
        r = router.Router()
        with tempfile.TemporaryDirectory() as root, patch.object(router, 'RUN', Path(root)), \
                patch.object(r, 'safety'), patch.object(r, 'active', return_value=set()), \
                patch.object(router, 'listening', return_value=False), \
                patch.object(router, 'systemctl', side_effect=['', 'failed', '']) as ctl:
            with self.assertRaisesRegex(router.RouterError, 'failed'):
                r.ensure('ornith-122b')
            self.assertEqual([c.args[:2] for c in ctl.call_args_list], [
                ('start', 'ornith-server.service'),
                ('show', 'ornith-server.service'), ('stop', 'ornith-server.service')])

    def test_fault_latch_refuses_without_service_mutation(self):
        with tempfile.TemporaryDirectory() as root, patch.object(router, 'RUN', Path(root)):
            (Path(root) / 'TRIPPED').touch()
            with patch.object(router, 'systemctl') as ctl:
                with self.assertRaisesRegex(router.RouterError, 'latch'):
                    router.Router().ensure('ornith-122b')
                ctl.assert_not_called()


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.release = threading.Event()
        self.started = threading.Event()
        self.finished = threading.Event()
        self.ensured = []
        case = self

        class Backend(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: first\n\n')
                self.wfile.flush()
                case.started.set()
                case.release.wait(5)
                try:
                    self.wfile.write(b'data: [DONE]\n\n')
                except OSError:
                    pass
                case.finished.set()

        self.backend = ThreadingHTTPServer(('127.0.0.1', 0), Backend)
        self.proxy = ThreadingHTTPServer(('127.0.0.1', 0), router.Handler)
        self.proxy.router = router.Router()

        def ensure(model):
            case.ensured.append(model)
            return self.backend.server_port

        self.proxy.router.ensure = ensure
        self.threads = []
        for server in (self.backend, self.proxy):
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.threads.append(thread)

    def tearDown(self):
        self.release.set()
        for server in (self.proxy, self.backend):
            server.shutdown()
            server.server_close()

    def request(self, path, model):
        conn = http.client.HTTPConnection('127.0.0.1', self.proxy.server_port, timeout=8)
        conn.request('POST', path, json.dumps({'model': model}), {'Content-Type': 'application/json'})
        return conn, conn.getresponse()

    def test_stream_blocks_switch_until_eof_even_after_disconnect(self):
        conn, res = self.request('/v1/chat/completions', 'flash-next-ud-iq3xxs')
        self.assertEqual(res.status, 200)
        self.assertTrue(self.started.wait(2))
        res.close()
        conn.close()
        complete = threading.Event()
        errors = []

        def switch():
            try:
                c, response = self.request('/prepare', 'ornith-122b')
                self.assertEqual(json.loads(response.read())['model'], 'ornith-122b')
                c.close()
            except Exception as exc:
                errors.append(exc)
            finally:
                complete.set()

        thread = threading.Thread(target=switch)
        thread.start()
        self.assertFalse(complete.wait(0.1))
        self.assertEqual(self.ensured, ['flash-next-ud-iq3xxs'])
        self.release.set()
        self.assertTrue(complete.wait(3))
        thread.join()
        self.assertEqual(errors, [])
        self.assertTrue(self.finished.is_set())
        self.assertEqual(self.ensured, ['flash-next-ud-iq3xxs', 'ornith-122b'])

    def test_unknown_model_and_start_failure_are_http_errors(self):
        c, response = self.request('/prepare', 'not-a-model')
        self.assertEqual(response.status, 400)
        response.read()
        c.close()
        self.assertEqual(self.ensured, [])

        def fail(model):
            raise router.RouterError('engine refused startup')

        self.proxy.router.ensure = fail
        c, response = self.request('/v1/chat/completions', 'ornith-122b')
        self.assertEqual(response.status, 503)
        self.assertIn('refused startup', response.read().decode())
        c.close()


if __name__ == '__main__':
    unittest.main()
