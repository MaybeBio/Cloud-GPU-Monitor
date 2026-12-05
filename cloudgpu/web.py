from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cloudgpu.dashboard import DashboardService, snapshot_payload

WEBUI_PATH = Path(__file__).with_name("webui.html")


def create_web_server(service, *, host="127.0.0.1", port=8787):
    html = WEBUI_PATH.read_text(encoding="utf-8")

    include_account = _is_loopback(host)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/snapshot":
                payload = snapshot_payload(
                    service.state(),
                    include_account=include_account,
                )
                body = json.dumps(
                    payload, ensure_ascii=False
                ).encode("utf-8")
                self._send(
                    body, "application/json; charset=utf-8"
                )
            elif path in ("/", "/index.html"):
                self._send(
                    html.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
            else:
                self.send_error(404)

        def _send(self, body, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def run_web(
    config,
    *,
    host="127.0.0.1",
    port=8787,
    open_browser=True,
    allow_lan=False,
    adapters=None,
    env=None,
    service=None,
) -> int:
    if not allow_lan and not _is_loopback(host):
        raise ValueError(
            "非 loopback 地址需要 --allow-lan"
        )
    active = service or DashboardService(
        config, adapters=adapters, env=env
    )
    server = create_web_server(
        active, host=host, port=port
    )
    actual_port = server.server_address[1]
    url = f"http://{_browser_host(host)}:{actual_port}/"
    print(f"Web 面板: {url}")
    notice = _lan_notice(host, allow_lan)
    if notice:
        import sys

        print(notice, file=sys.stderr)
    active.start()
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        active.stop()
    return 0


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


def _browser_host(host: str) -> str:
    if host in ("0.0.0.0", "::", ""):
        return "127.0.0.1"
    if host == "::1":
        return "[::1]"
    return host


def _lan_notice(host: str, allow_lan: bool):
    if allow_lan and not _is_loopback(host):
        return (
            "警告: Web 面板未鉴权，当前绑定 "
            f"{host}，局域网内可见"
        )
    return None
