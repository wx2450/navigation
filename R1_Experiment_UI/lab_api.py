"""Loopback UI and automation share this service. No raw serial requests."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from mimetypes import guess_type
from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import parse_qs, urlsplit
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError
import json

from lab_common import ROOT, json_data

STATIC = {'/': 'index.html', '/style.css': 'style.css', '/app.js': 'app.js'}


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, lab):
        super().__init__(('127.0.0.1', port), Handler)
        self.lab = lab
        self.token = token_urlsafe(32)
        self.host = f'127.0.0.1:{self.server_port}'
        self.origin = 'http://' + self.host


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, data, kind='application/json; charset=utf-8', status=200):
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Content-Security-Policy', "default-src 'self'; frame-ancestors 'none'; img-src 'self' blob:; object-src 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (ConnectionResetError, BrokenPipeError):
            pass

    def reply_json(self, value, status=200):
        self.reply(json_data(value), status=status)

    def allowed(self):
        return (self.headers.get('Host') == self.server.host and
                self.headers.get('Origin') in (None, self.server.origin))

    def do_GET(self):
        if not self.allowed():
            self.reply_json({'error': 'LOCAL_ORIGIN_REQUIRED'}, 403)
            return
        parts = urlsplit(self.path)
        path = parts.path
        lab = self.server.lab
        if path in STATIC:
            file = ROOT/'web'/STATIC[path]
            self.reply(file.read_bytes(), (guess_type(file)[0] or 'text/plain')+'; charset=utf-8')
        elif path == '/api/session':
            self.reply_json({'token': self.server.token, 'session': lab.id})
        elif path == '/api/status':
            self.reply_json(lab.status())
        elif path == '/api/events':
            self.reply_json(lab.recent_events())
        elif path == '/api/frame':
            options = parse_qs(parts.query)
            name = options.get('kind', ['raw'])[0]
            identity = options.get('id', [''])[0]
            if name not in ('raw', 'overlay') or not identity.isdecimal():
                self.reply_json({'error': 'INVALID_FRAME_REQUEST'}, 400)
                return
            entry = lab.get_frame(int(identity), raw=name == 'raw')
            value = entry.get(name) if entry else None
            if value is None:
                self.reply_json({'error': 'FRAME_UNAVAILABLE'}, 404)
            else:
                kind = 'image/png' if name == 'overlay' else {'jpg':'image/jpeg','jpeg':'image/jpeg','png':'image/png','bmp':'image/bmp'}[entry['ext']]
                self.reply(value, kind)
        else:
            self.reply_json({'error': 'UNKNOWN_PATH'}, 404)

    def do_POST(self):
        if not self.allowed() or self.headers.get('X-R1-Session') != self.server.token:
            self.reply_json({'error': 'SESSION_REQUIRED'}, 403)
            return
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 <= size <= 65536 or not self.path.startswith('/api/ops/'):
                raise ValueError('请求路径或长度错误')
            payload = json.loads(self.rfile.read(size) or b'{}')
            if not isinstance(payload, dict):
                raise ValueError('操作参数必须是 JSON 对象')
            result = dispatch(self.server.lab, self.path.removeprefix('/api/ops/'), payload)
            self.reply_json(result)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
            self.reply_json({'error': str(error), 'type': type(error).__name__}, 400)


def dispatch(lab, operation, args):
    if operation in ('claim', 'release', 'motion') and lab.road_follow_mode and not lab.usb_manual_capture_mode:
        raise ValueError('道路跟随仅由本地新帧控制，使用独立启动入口或人工 STOP')
    if operation == 'devices':
        return lab.devices()
    if operation == 'connect':
        return lab.connect(**args)
    if operation == 'demo':
        return lab.connect(replay=ROOT/'baseline'/'assets'/'fixtures'/'map_views', loop=True, fps=3)
    if operation == 'disconnect':
        lab.disconnect()
    elif operation == 'usb-connect':
        return lab.usb_connect(**args)
    elif operation == 'target':
        lab.set_target(args['target'])
    elif operation == 'observe':
        return lab.observe(**args)
    elif operation == 'record-start':
        return {'path': lab.start_recording(args)}
    elif operation in ('record-pause', 'record-resume'):
        lab.pause_recording(operation == 'record-pause')
    elif operation == 'record-stop':
        return lab.stop_recording()
    elif operation == 'authorize-motion':
        return lab.grant(args)
    elif operation == 'manual-enable':
        return lab.enable_manual_capture()
    elif operation == 'claim':
        return {'control_token': lab.claim_manual_capture(args['owner']) if lab.usb_manual_capture_mode
                else lab.motion.claim(args['owner'])}
    elif operation == 'release':
        lab.motion.release(args['token'])
    elif operation == 'motion':
        if lab.usb_manual_capture_mode:
            return lab.submit_manual_intent(**args)
        return {'request_id': lab.motion.command(args['token'], args['speeds'], args['duration'], request_id=args.get('request_id'))}
    elif operation == 'bench-stop-trial':
        return lab.begin_operator_stop_trial()
    elif operation == 'road-follow-start':
        return lab.begin_road_follow()
    elif operation == 'stop':
        lab.motion.stop('OPERATOR_STOP', revoke=True)
    elif operation == 'annotation':
        lab.emit('events', {'event': 'annotation', 'text': str(args['text'])[:2000]})
    elif operation == 'open-recording-folder':
        import os

        record = lab.record.status().get('path') or (lab.last_record or {}).get('path')
        folder = Path(record) if record else lab.data/'experiments'
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)
    else:
        raise ValueError('未注册的实验操作')
    return {'ok': True}


class Client:
    def __init__(self, port=8765):
        self.base = f'http://127.0.0.1:{port}'
        self.opener = build_opener(ProxyHandler({}))
        self.token = None

    def _request(self, path, data=None):
        headers = {'X-R1-Session': self.token, 'Content-Type': 'application/json'} if data is not None else {}
        try:
            with self.opener.open(Request(self.base+path, data=json_data(data) if data is not None else None,
                                          headers=headers), timeout=60) as response:
                return json.load(response)
        except HTTPError as err:
            raise RuntimeError(json.load(err).get('error', str(err))) from err

    def status(self):
        return self._request('/api/status')

    def events(self):
        return self._request('/api/events')

    def call(self, operation, **args):
        self.token = self.token or self._request('/api/session')['token']
        return self._request('/api/ops/'+operation, args)
