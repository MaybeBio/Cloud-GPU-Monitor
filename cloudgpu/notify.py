from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Protocol, Sequence

HttpPost = Callable[[str, dict, bool], dict]


class NotifierError(RuntimeError):
    """通知发送失败。"""


class NotifierConfigError(RuntimeError):
    """通知渠道配置缺失或不可用。"""


@dataclass(frozen=True)
class AlertEvent:
    kind: str
    title: str
    body: str


class Notifier(Protocol):
    name: str

    def send(self, event: AlertEvent) -> None:
        ...


class TerminalNotifier:
    name = "terminal"

    def __init__(self, stream=None) -> None:
        self._stream = stream or sys.stdout

    def send(self, event: AlertEvent) -> None:
        print(f"\a\n[{event.kind}] {event.title}\n{event.body}", file=self._stream)


class DesktopNotifier:
    name = "desktop"

    def __init__(self, runner=None, which=None) -> None:
        self._which = which or shutil.which
        self._runner = runner or _run_command
        if self._which("notify-send"):
            self._command = "notify-send"
        elif self._which("osascript"):
            self._command = "osascript"
        else:
            raise NotifierConfigError(
                "桌面通知不可用，需要 notify-send 或 osascript"
            )

    def send(self, event: AlertEvent) -> None:
        if self._command == "notify-send":
            command = [
                "notify-send",
                "--app-name=cloudgpu",
                "--urgency=critical",
                event.title,
                event.body,
            ]
        else:
            script = (
                f"display notification {json.dumps(event.body, ensure_ascii=False)} "
                f"with title {json.dumps(event.title, ensure_ascii=False)}"
            )
            command = ["osascript", "-e", script]
        self._runner(command)


class _WebhookNotifier:
    name = ""
    env_variable = ""
    secret_label = ""

    def __init__(self, secret: str, post: Optional[HttpPost] = None) -> None:
        self._secret = secret
        self._post = post or _http_post
        self._last_response = None

    def send(self, event: AlertEvent) -> None:
        raise NotImplementedError


class ServerChanNotifier(_WebhookNotifier):
    name = "serverchan"
    env_variable = "CLOUDGPU_SERVERCHAN_KEY"
    secret_label = "key"

    def send(self, event: AlertEvent) -> None:
        match = re.match(r"sctp(\d+)t", self._secret)
        if match:
            url = (
                f"https://{match.group(1)}.push.ft07.com/send/"
                f"{self._secret}.send"
            )
        else:
            url = f"https://sctapi.ftqq.com/{self._secret}.send"
        response = self._post(
            url,
            {"title": event.title, "desp": event.body},
            True,
        )
        if response.get("code") != 0:
            raise NotifierError(
                f"Server酱推送失败 code={response.get('code')}"
            )


class PushPlusNotifier(_WebhookNotifier):
    name = "pushplus"
    env_variable = "CLOUDGPU_PUSHPLUS_TOKEN"
    secret_label = "token"

    def send(self, event: AlertEvent) -> None:
        response = self._post(
            "https://www.pushplus.plus/send",
            {
                "token": self._secret,
                "title": event.title,
                "content": event.body,
                "template": "txt",
            },
            False,
        )
        if response.get("code") != 200:
            raise NotifierError(
                f"PushPlus 推送失败 code={response.get('code')}"
            )


class WxPusherNotifier(_WebhookNotifier):
    name = "wxpusher"
    env_variable = "CLOUDGPU_WXPUSHER_TOKEN"
    secret_label = "spt"

    def send(self, event: AlertEvent) -> None:
        response = self._post(
            "https://wxpusher.zjiecode.com/api/send/message/simple-push",
            {
                "spt": self._secret,
                "summary": event.title,
                "content": f"{event.title}\n{event.body}",
                "contentType": 1,
            },
            False,
        )
        if not (response.get("code") == 1000 or response.get("success") is True):
            raise NotifierError(
                f"WxPusher 推送失败 code={response.get('code')}"
            )


class WeComNotifier(_WebhookNotifier):
    name = "wecom"
    env_variable = "CLOUDGPU_WECOM_WEBHOOK"
    secret_label = "webhook"

    def send(self, event: AlertEvent) -> None:
        url = self._secret
        if not url.startswith("http"):
            url = (
                "https://qyapi.weixin.qq.com/cgi-bin/webhook/send"
                f"?key={url}"
            )
        response = self._post(
            url,
            {
                "msgtype": "text",
                "text": {"content": f"{event.title}\n{event.body}"},
            },
            False,
        )
        if response.get("errcode") != 0:
            raise NotifierError(
                f"企业微信推送失败 errcode={response.get('errcode')}"
            )


class CompositeNotifier:
    name = "composite"

    def __init__(self, notifiers: Sequence[Notifier], warn=None) -> None:
        self._notifiers = list(notifiers)
        self._warn = warn or (
            lambda message: print(message, file=sys.stderr)
        )

    def send(self, event: AlertEvent) -> None:
        for notifier in self._notifiers:
            try:
                notifier.send(event)
            except Exception as exc:
                self._warn(f"{notifier.name} 通知失败: {exc}")


CHANNEL_ENV = {
    "serverchan": "CLOUDGPU_SERVERCHAN_KEY",
    "pushplus": "CLOUDGPU_PUSHPLUS_TOKEN",
    "wxpusher": "CLOUDGPU_WXPUSHER_TOKEN",
    "wecom": "CLOUDGPU_WECOM_WEBHOOK",
}


def build_notifiers(
    names: Sequence[str],
    *,
    env: Optional[Mapping[str, str]] = None,
    post: Optional[HttpPost] = None,
    runner=None,
    which=None,
    stream=None,
    warn=None,
) -> list[Notifier]:
    resolved_env = os.environ if env is None else env
    notifiers = []
    for name in names:
        if name == "terminal":
            notifiers.append(TerminalNotifier(stream=stream))
        elif name == "desktop":
            notifiers.append(DesktopNotifier(runner=runner, which=which))
        elif name in CHANNEL_ENV:
            variable = CHANNEL_ENV[name]
            secret = (resolved_env.get(variable) or "").strip()
            if not secret:
                raise NotifierConfigError(f"缺少环境变量 {variable}")
            if name == "serverchan":
                notifiers.append(ServerChanNotifier(secret, post=post))
            elif name == "pushplus":
                notifiers.append(PushPlusNotifier(secret, post=post))
            elif name == "wxpusher":
                notifiers.append(WxPusherNotifier(secret, post=post))
            else:
                notifiers.append(WeComNotifier(secret, post=post))
        else:
            raise NotifierConfigError(f"未知通知渠道: {name}")
    return notifiers


def _run_command(command: Sequence[str]) -> None:
    try:
        subprocess.run(
            command,
            check=True,
            timeout=10,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise NotifierError(f"桌面通知失败: {exc}") from exc


def _http_post(url: str, payload: dict, form: bool) -> dict:
    if form:
        body = urllib.parse.urlencode(payload).encode("utf-8")
        content_type = "application/x-www-form-urlencoded"
    else:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        content_type = "application/json"

    try:
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": content_type},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            raw = response.read()
    except ValueError:
        raise NotifierError("通知请求失败: URL 非法") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", None) or type(exc).__name__
        raise NotifierError(f"通知请求失败: {reason}") from None

    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NotifierError(f"通知响应不是合法 JSON: {exc}") from exc

    if not isinstance(result, dict):
        raise NotifierError("通知响应格式异常: 顶层不是对象")
    return result
