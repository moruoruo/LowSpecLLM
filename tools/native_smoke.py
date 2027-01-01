"""Native end-to-end check using only public, pinned downloads and a temporary data directory."""
from pathlib import Path
import json
import platform
import sys
import tempfile
import threading
import time
import urllib.request

if len(sys.argv) > 1:
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lowspecllm.engine_assets import native_engine, platform_engine
from lowspecllm.server import AppState, ThreadingHTTPServer, _make_handler
from lowspecllm.runtime import local_open


def smoke(root):
    state = AppState(root)
    server = ThreadingHTTPServer(('127.0.0.1', 0), _make_handler(state))
    state.gateway_port = server.server_port
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.guard.start()

    def api(path, data=None):
        req = urllib.request.Request(f'http://127.0.0.1:{server.server_port}'+path,
            data=json.dumps(data).encode() if data is not None else None,
            headers={'Content-Type': 'application/json'})
        with local_open(req, timeout=160) as response:
            return json.load(response)

    try:
        plans = api('/api/plans')
        print(plans['hardware'], flush=True)
        assert plans['hardware']['gpu'] != "Microsoft Basic Render Driver"
        native = native_engine()
        assert native == platform_engine(platform.system(), platform.machine()) and native, native
        plan = next(p for p in plans['plans'] if p['id'] == 'qwen05')
        assert plan['available'] and plan['runtime_profile'] == native, plan
        assert sum(p['recommended'] for p in plans['plans']) == 1
        status = api('/api/deploy', {'id': 'qwen05'})
        last = ''
        deadline = time.monotonic() + 480
        while status['phase'] not in ('ready', 'failed', 'cancelled'):
            assert time.monotonic() < deadline, status
            time.sleep(.35)
            status = api('/api/deploy')
            step = (status['phase'], status['file'], int(status['percent'])//20)
            if step != last:
                print(step, flush=True)
                last = step
        if status['phase'] != 'ready':
            print(state.supervisor.status(state.upstream_url)['log_tail'][-8:])
            raise RuntimeError(status['error'])
        answer = api('/v1/chat/completions', dict(model='local-model', temperature=0, max_tokens=64,
            messages=[dict(role='user', content='请只输出数字，2加3等于多少？')]))['choices'][0]['message']['content']
        print('Native inference', native, status['engine'], answer, flush=True)
        assert '5' in answer
        assert api('/api/backend/stop', {})['stopped']
        assert not state.supervisor.running() and api('/api/deploy')['phase'] == 'idle'
        same = next(p for p in api('/api/plans')['plans'] if p['id'] == 'qwen05')
        assert same['installed'] and same['download_bytes'] == 0, same
    finally:
        state.deployment.cancel()
        state.supervisor.stop()
        state.guard.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix='本地 部署 ') as folder:
        smoke(Path(folder))
