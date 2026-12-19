"""Live web demo: type a trip request and watch two agents share a cache.

    sh scripts/webdemo.sh         # starts the local model and this page, opens a browser
    cd python && python3 -m lab.webdemo --config ../configs/local/poc01_agents.json

Standard library only. The page listens on this machine only (127.0.0.1), runs one
conversation at a time, and streams events to the browser as lines of JSON.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .bench import _setup
from .chat_agents import DEFAULT_REQUEST, LAYOUTS, default_guide, pause, run_conversation
from .vllm_backend import VllmBackend

PAGE = Path(__file__).with_name("web") / "index.html"
LIMITS = {"request": 800, "guide": 12000}
BUSY = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version = "LabDemo"
    config, model = {}, ("", "")

    def log_message(self, *args):  # keep the terminal clean
        pass

    def _allowed_host(self) -> bool:
        # Refuses requests that reach this page under another name (DNS rebinding).
        port = self.server.server_address[1]
        return self.headers.get("Host") in ("127.0.0.1:%d" % port, "localhost:%d" % port)

    def _send(self, status, body: bytes, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed_host():
            return self._send(403, b'{"error": "host not allowed"}')
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/defaults":
            body = {"request": DEFAULT_REQUEST, "guide": default_guide(), "model": self.model[0],
                    "limits": LIMITS, "block_size": self.config.get("block_size", 16)}
            return self._send(200, json.dumps(body).encode())
        self._send(404, b'{"error": "not found"}')

    def do_POST(self):
        if not self._allowed_host():
            return self._send(403, b'{"error": "host not allowed"}')
        if self.path != "/api/run" or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            return self._send(404, b'{"error": "not found"}')
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 40000:
                raise ValueError("body size")
            job = json.loads(self.rfile.read(length))
            request, guide = str(job["request"]).strip(), str(job["guide"]).strip()
            layouts = LAYOUTS if job["layout"] == "both" else (job["layout"],)
            rounds = int(job["rounds"])
            if (not request or not guide or len(request) > LIMITS["request"] or len(guide) > LIMITS["guide"]
                    or not set(layouts) <= set(LAYOUTS) or rounds not in (1, 2, 3)):
                raise ValueError("fields")
            reset = bool(job.get("reset", True))
            pace = float(job.get("pace", 0))
            if pace not in (0.0, 3.0, 6.0):
                raise ValueError("pace")
        except (ValueError, KeyError, TypeError):
            return self._send(400, b'{"error": "bad request"}')
        if not BUSY.acquire(blocking=False):
            return self._send(409, b'{"error": "a conversation is already running"}')
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self._stream(request, guide, layouts, rounds, reset, pace)
        finally:
            BUSY.release()

    def _stream(self, request, guide, layouts, rounds, reset, pace):
        stopped = []

        def emit(event):
            try:
                self.wfile.write((json.dumps(event) + "\n").encode())
                self.wfile.flush()
            except OSError:  # the browser went away: stop generating
                stopped.append(True)

        backend = VllmBackend(self.config["base_url"], self.config["model"])
        try:
            for layout in layouts:
                if layout != layouts[0]:
                    pause(pace * 2, lambda: bool(stopped))
                turns = run_conversation(backend, self.model, layout, guide, request, rounds,
                                         self.config.get("chat_max_output_tokens", 70), emit,
                                         reset_cache=reset, should_stop=lambda: bool(stopped), pace=pace)
                waits = [t["ttft_ms"] for t in turns if t["ttft_ms"] is not None]
                emit({"type": "done", "layout": layout, "total_wait_ms": sum(waits), "turns": len(turns)})
                if stopped:
                    return
        except Exception as error:  # shown in the page; the server keeps running
            emit({"type": "error", "message": "%s: %s" % (type(error).__name__, error)})


def warm_up(config, model):
    """One throwaway request so the first visible turn is not slowed by model start-up."""
    backend = VllmBackend(config["base_url"], config["model"])
    run_conversation(backend, model, "shared", default_guide(), DEFAULT_REQUEST, 1, 8,
                     lambda event: None)
    backend.reset_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8800)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    _, _, model = _setup(config)  # fails early if the model server is not up
    Handler.config, Handler.model = config, model
    print("Warming up the model...", flush=True)
    warm_up(config, model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("Demo page: http://127.0.0.1:%d   (Ctrl-C to stop)" % args.port, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
