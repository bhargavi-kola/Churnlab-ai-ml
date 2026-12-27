"""Local-only, dependency-light web app. Run train.py before launching."""
from __future__ import annotations
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
from predict import score_customer

ROOT = Path(__file__).resolve().parent

def make_handler(bundle, metrics):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def json_response(self, status, value):
            self.respond(status, json.dumps(value).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path == "/":
                self.respond(200, (ROOT / "web/index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/metrics":
                self.json_response(200, metrics)
            elif self.path == "/health":
                self.json_response(200, {"status": "ok"})
            else:
                self.json_response(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/predict":
                self.json_response(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 1 <= length <= 16000:
                    self.json_response(400, {"error": "Request body is empty or too large"})
                    return
                if not self.headers.get("Content-Type", "").startswith("application/json"):
                    self.json_response(415, {"error": "Use application/json"})
                    return
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("Expected JSON object")
                self.json_response(200, score_customer(bundle, payload))
            except (ValueError, TypeError):
                self.json_response(400, {"error": "Invalid features or JSON. Review your inputs."})
    return Handler

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    try:
        bundle = joblib.load(args.artifacts / "model.joblib")
        metrics = json.loads((args.artifacts / "metrics.json").read_text(encoding="utf-8"))
    except OSError:
        parser.error("Run python train.py first")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(bundle, metrics))
    print(f"ChurnLab local demo: http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
