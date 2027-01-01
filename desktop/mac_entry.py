"""Local gateway child process of MacLauncher. Never write into the app bundle."""
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent))
if Path("/etc/ssl/cert.pem").is_file():
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")

from lowspecllm.server import AppState, ThreadingHTTPServer, _make_handler


def serve(root, ready=None):
    root.mkdir(parents=True, exist_ok=True)
    parent = os.getppid()
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    state = AppState(root)
    with ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state)) as server:
        state.gateway_port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        state.guard.start()
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/"
            if ready is None:
                from lowspecllm.runtime import local_open
                import json
                with local_open(url, 10) as response:
                    assert b"LowSpecLLM" in response.read()
                with local_open(url + "api/plans", 30) as response:
                    assert len(json.load(response)["plans"]) == 5
                return
            ready.write_text(url, encoding="ascii")
            while os.getppid() == parent and not stop.wait(1):
                pass
        finally:
            server.shutdown()
            state.deployment.cancel()
            if state.deployment.worker:
                state.deployment.worker.join(3)
            state.supervisor.stop()
            state.guard.close()


if __name__ == "__main__":
    if sys.argv[1] == "--self-test":
        with tempfile.TemporaryDirectory() as tmp:
            serve(Path(tmp))
    else:
        serve(Path.home() / "Library/Application Support/LowSpecLLM", Path(sys.argv[1]))
