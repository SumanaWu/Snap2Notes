"""A long-lived local VLM process: GLM-OCR and the verifier stay loaded between jobs (WP2.4).

The web app starts one server and passes its socket to every pipeline run through the
``SNAP2NOTES_VLM_SERVER`` environment variable; ``vlm_content.worker`` then sends its
requests here instead of loading the models again.  The CLI keeps the one-shot workers.

Protocol: one JSON object per line over a Unix socket.
  request  {"model": path, "backend": "mlx", "device": "auto", "quantization": "none",
            "image": path, "prompt": text, "max_tokens": n}
  response {"text": ..., "seconds": ...} or {"error": ...}
Only local files are read; nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

ENVIRONMENT = 'SNAP2NOTES_VLM_SERVER'


class RemoteBackend:
    """Same interface as the in-process backends, served by ``serve``."""

    def __init__(self, address, model, backend='mlx', device='auto', quantization='none'):
        self.address = str(address)
        self.options = {'model': str(model), 'backend': backend, 'device': device, 'quantization': quantization}

    def generate(self, image, prompt, max_tokens=3072):
        request = {**self.options, 'image': str(image), 'prompt': prompt, 'max_tokens': max_tokens}
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(self.address)
            connection.sendall(json.dumps(request).encode('utf-8') + b'\n')
            reply = b''
            while not reply.endswith(b'\n'):
                chunk = connection.recv(1 << 16)
                if not chunk:
                    break
                reply += chunk
        answer = json.loads(reply.decode('utf-8'))
        if 'error' in answer:
            raise RuntimeError('VLM server: ' + answer['error'])
        return answer['text']

    def clear_cache(self):
        pass


def available(address=None):
    address = address or os.environ.get(ENVIRONMENT)
    # The resident server uses a Unix socket; without one (Windows) the pipeline loads the model itself.
    if not hasattr(socket, 'AF_UNIX') or not address or not Path(address).exists():
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(2)
            connection.connect(str(address))
            connection.sendall(b'{"ping": true}\n')
            return connection.recv(64).startswith(b'{')
    except OSError:
        return False


def serve(address):
    from recognition.vlm_backends import create_backend
    from runtime.runtime_support import configure_environment
    configure_environment()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    address = Path(address)
    address.unlink(missing_ok=True)
    loaded = {}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(address))
        os.chmod(address, 0o600)
        server.listen(4)
        print('VLM server ready on', address, flush=True)
        while True:
            connection, _ = server.accept()
            with connection:
                data = b''
                while not data.endswith(b'\n'):
                    chunk = connection.recv(1 << 16)
                    if not chunk:
                        break
                    data += chunk
                try:
                    request = json.loads(data.decode('utf-8'))
                    if request.get('ping'):
                        connection.sendall(b'{"ok": true}\n')
                        continue
                    key = (request['model'], request['backend'], request['device'], request['quantization'])
                    if key not in loaded:
                        loaded[key] = create_backend(request['backend'], request['model'], request['device'], request['quantization'])
                    model = loaded[key]
                    start = time.time()
                    text = model.generate(request['image'], request['prompt'], max_tokens=int(request['max_tokens']))
                    model.clear_cache()
                    reply = {'text': text, 'seconds': round(time.time() - start, 2)}
                except Exception as error:  # report to the client; keep serving
                    reply = {'error': f'{type(error).__name__}: {error}'}
                connection.sendall(json.dumps(reply, ensure_ascii=False).encode('utf-8') + b'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', required=True)
    serve(parser.parse_args().socket)


if __name__ == '__main__':
    main()
