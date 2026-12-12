from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from cloudgpu.dashboard import DashboardService, snapshot_payload
from cloudgpu.fields import extra_fields
from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
)

WEBUI_PATH = Path(__file__).with_name("webui.html")


def create_web_server(service, *, host="127.0.0.1", port=8787):
    html = WEBUI_PATH.read_text(encoding="utf-8")

    include_account = _is_loopback(host)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/api/snapshot":
                payload = snapshot_payload(
                    service.state(),
                    include_account=include_account,
                    include_detail_fields=True,
                )
                body = json.dumps(
                    payload, ensure_ascii=False
                ).encode("utf-8")
                self._send(
                    body, "application/json; charset=utf-8"
                )
            elif path == "/api/autodl/machines":
                self._autodl_machines(parsed)
            elif path in ("/", "/index.html"):
                self._send(
                    html.encode("utf-8"),
                    "text/html; charset=utf-8",
                )
            else:
                self.send_error(404)

        def _autodl_machines(self, parsed):
            query = parse_qs(parsed.query)
            region = (query.get("region") or [""])[0]
            gpu_model = (query.get("gpu_model") or [""])[0]
            try:
                min_idle = int(
                    (query.get("min_idle") or ["0"])[0]
                )
            except ValueError:
                self._json_error("min_idle 非法", 400)
                return
            try:
                rows = service.autodl_machines(
                    region, gpu_model, min_idle=min_idle
                )
            except (AuthRequiredError, AuthFailedError) as exc:
                self._json_error(
                    str(exc), 401, kind="auth"
                )
                return
            except ValueError as exc:
                self._json_error(str(exc), 400)
                return
            except AdapterError as exc:
                self._json_error(
                    "AutoDL 机器明细查询失败", 502
                )
                return
            payload = {
                "region": region,
                "gpu_model": gpu_model,
                "machines": [
                    _offer_payload(row) for row in rows
                ],
            }
            body = json.dumps(
                payload, ensure_ascii=False
            ).encode("utf-8")
            self._send(
                body, "application/json; charset=utf-8"
            )

        def _json_error(self, message, status, *, kind=None):
            payload = {"error": message}
            if kind:
                payload["kind"] = kind
            body = json.dumps(
                payload, ensure_ascii=False
            ).encode("utf-8")
            self._send(
                body,
                "application/json; charset=utf-8",
                status=status,
            )

        def _send(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)


def _offer_payload(offer) -> dict:
    data = offer.to_dict()
    extra = dict(data.get("extra") or {})
    extra.pop("raw", None)
    data["extra"] = extra
    data["detail_fields"] = extra_fields(offer)
    return data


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
