"""Preview the development UI with in-memory data. No directory listing or file API."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from build import package, app_page
from prepare import SPLIT


class Preview(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        body = app_page(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html;charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    payload = json.dumps(package(SPLIT["dev"]),allow_nan=False,separators=(",", ":")).replace("<", r"\u003c")
    with HTTPServer(("127.0.0.1", 8764), Preview) as http:
        print("http://127.0.0.1:8764/",flush=True)
        try:
            http.serve_forever(poll_interval=0.3)
        except KeyboardInterrupt:
            pass
