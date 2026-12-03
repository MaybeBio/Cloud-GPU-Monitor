import io
import unittest

from cloudgpu.notify import (
    AlertEvent,
    CompositeNotifier,
    DesktopNotifier,
    NotifierConfigError,
    NotifierError,
    PushPlusNotifier,
    ServerChanNotifier,
    TerminalNotifier,
    WeComNotifier,
    WxPusherNotifier,
    build_notifiers,
)


class TerminalNotifierTests(unittest.TestCase):
    def test_prints_bell_and_event(self):
        stream = io.StringIO()
        TerminalNotifier(stream=stream).send(
            AlertEvent("available", "有卡", "空闲 1 张")
        )
        text = stream.getvalue()
        self.assertIn("\a", text)
        self.assertIn("有卡", text)
        self.assertIn("空闲 1 张", text)


class DesktopNotifierTests(unittest.TestCase):
    def test_uses_notify_send_on_linux(self):
        commands = []
        notifier = DesktopNotifier(
            runner=commands.append,
            which=lambda name: (
                "/usr/bin/notify-send" if name == "notify-send" else None
            ),
        )
        notifier.send(AlertEvent("available", "有卡", "空闲 1 张"))
        self.assertEqual(commands[0][0], "notify-send")
        self.assertIn("有卡", commands[0])

    def test_uses_osascript_on_macos(self):
        commands = []
        notifier = DesktopNotifier(
            runner=commands.append,
            which=lambda name: (
                "/usr/bin/osascript" if name == "osascript" else None
            ),
        )
        notifier.send(AlertEvent("available", "有卡", "空闲 1 张"))
        self.assertEqual(commands[0][0], "osascript")

    def test_unsupported_desktop_raises_config_error(self):
        with self.assertRaises(NotifierConfigError):
            DesktopNotifier(which=lambda name: None)


class WeChatNotifierTests(unittest.TestCase):
    def test_serverchan_uses_form_and_success_code(self):
        calls = []

        def post(url, payload, form):
            calls.append((url, payload, form))
            return {"code": 0}

        ServerChanNotifier("SCT123", post=post).send(
            AlertEvent("available", "t", "b")
        )
        self.assertEqual(calls[0][0], "https://sctapi.ftqq.com/SCT123.send")
        self.assertTrue(calls[0][2])
        self.assertEqual(calls[0][1]["title"], "t")

    def test_serverchan_supports_sctp_key(self):
        calls = []
        ServerChanNotifier(
            "sctp123tABC",
            post=lambda *a: calls.append(a) or {"code": 0},
        ).send(AlertEvent("available", "t", "b"))
        self.assertIn("123.push.ft07.com", calls[0][0])

    def test_pushplus_payload(self):
        calls = []
        PushPlusNotifier(
            "tok", post=lambda *a: calls.append(a) or {"code": 200}
        ).send(AlertEvent("available", "t", "b"))
        self.assertEqual(calls[0][1]["token"], "tok")
        self.assertEqual(calls[0][1]["template"], "txt")

    def test_wxpusher_payload(self):
        calls = []
        WxPusherNotifier(
            "spt", post=lambda *a: calls.append(a) or {"code": 1000}
        ).send(AlertEvent("available", "t", "b"))
        self.assertEqual(calls[0][1]["spt"], "spt")
        self.assertEqual(calls[0][1]["contentType"], 1)

    def test_wecom_payload(self):
        calls = []
        WeComNotifier(
            "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=x",
            post=lambda *a: calls.append(a) or {"errcode": 0},
        ).send(AlertEvent("available", "t", "b"))
        self.assertEqual(calls[0][1]["msgtype"], "text")

    def test_failure_response_raises(self):
        with self.assertRaises(NotifierError):
            PushPlusNotifier(
                "tok", post=lambda *a: {"code": 500}
            ).send(AlertEvent("available", "t", "b"))

    def test_malformed_webhook_url_does_not_leak_secret(self):
        with self.assertRaises(NotifierError) as ctx:
            WeComNotifier(
                "https//qyapi.weixin.qq.com/cgi-bin/webhook/send"
                "?key=REALSECRET"
            ).send(AlertEvent("available", "t", "b"))
        self.assertNotIn("REALSECRET", str(ctx.exception))

    def test_missing_env_raises_config_error_with_variable_name(self):
        with self.assertRaises(NotifierConfigError) as ctx:
            build_notifiers(["wecom"], env={})
        self.assertIn("CLOUDGPU_WECOM_WEBHOOK", str(ctx.exception))
        self.assertNotIn("secret", str(ctx.exception))

    def test_unknown_channel_raises(self):
        with self.assertRaises(NotifierConfigError):
            build_notifiers(["sms"], env={})

    def test_composite_continues_after_one_failure(self):
        sent = []

        class Bad:
            name = "bad"

            def send(self, event):
                raise NotifierError("down")

        class Good:
            name = "good"

            def send(self, event):
                sent.append(event)

        warnings = []
        CompositeNotifier([Bad(), Good()], warn=warnings.append).send(
            AlertEvent("available", "t", "b")
        )
        self.assertEqual(len(sent), 1)
        self.assertEqual(len(warnings), 1)
