"""Small stdio MCP bridge for the already running local experiment service."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab_common import VERSION, json_data
from lab_api import Client

PROTOCOL = '2025-06-18'
ARGUMENTS = {'type': 'object', 'properties': {}, 'additionalProperties': False}
TOOLS = [
    {'name': 'get_status', 'description': 'Read R1 session, source, motion authorization and observations.', 'inputSchema': ARGUMENTS},
    {'name': 'get_events', 'description': 'Read the most recent R1 control, safety and experiment events.', 'inputSchema': ARGUMENTS},
    {'name': 'get_latest_image', 'description': 'Get a matched real or replay raw frame and V10 overlay. Read source before interpreting.',
     'inputSchema': {'type': 'object', 'properties': {'failures': {'type': 'boolean'}}, 'additionalProperties': False}},
]


def text_content(value):
    return {'type': 'text', 'text': json_data(value).decode('utf-8')}


def call(client, method, params):
    if method == 'initialize':
        return {'protocolVersion': PROTOCOL, 'capabilities': {'tools': {'listChanged': False}},
                'serverInfo': {'name': 'r1-observer', 'version': VERSION}}
    if method == 'ping':
        return {}
    if method == 'tools/list':
        return {'tools': TOOLS}
    if method != 'tools/call':
        raise LookupError('Method not found')
    name, args = params.get('name'), params.get('arguments', {})
    try:
        if name == 'get_status':
            items = [text_content(client.status())]
        elif name == 'get_events':
            items = [text_content(client.events()[-50:])]
        elif name == 'get_latest_image':
            rows = client.call('observe', count=1, failures=args.get('failures', False))
            items = [text_content(rows)]
            if rows:
                for kind in ('raw', 'overlay'):
                    if file := rows[0]['files'].get(kind):
                        image = Path(file)
                        types = {'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png'}
                        if image.suffix in types:
                            items.append({'type':'image','mimeType':types[image.suffix],
                                          'data':b64encode(image.read_bytes()).decode('ascii')})
        else:
            raise ValueError('Unknown tool')
        return {'content': items, 'isError': False}
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        return {'content': [text_content({'error': str(error)})], 'isError': True}


def run(client, stdin, stdout):
    for line in stdin:
        frame = {'jsonrpc': '2.0', 'id': None}
        try:
            message = json.loads(line)
            if 'id' not in message:
                continue
            frame['id'] = message['id']
            frame['result'] = call(client, message.get('method'), message.get('params', {}))
        except LookupError as error:
            frame['error'] = {'code': -32601, 'message': str(error)}
        except (TypeError, ValueError, AttributeError) as error:
            frame['error'] = {'code': -32600, 'message': str(error)}
        stdout.write(json_data(frame))
        stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    run(Client(args.port), sys.stdin.buffer, sys.stdout.buffer)
