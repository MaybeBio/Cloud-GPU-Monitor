import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from cloudgpu.errors import AdapterError, AuthFailedError
from cloudgpu.models import GpuOffer
from cloudgpu.watch import (
    SchedulerOptions,
    WatchJob,
    WatchState,
    run_watch_jobs,
)


class FakeNotifier:
    def __init__(self):
        self.events = []

    def send(self, event):
        self.events.append(event)


def offer(platform, kind, region, machine_id=None, free=1):
    return GpuOffer(
        platform=platform,
        service_kind=kind,
        gpu_model="RTX 4090",
        display_name="RTX 4090",
        description="",
        gpu_memory_gb=24,
        free=free,
        total=4,
        region=region,
        machine_id=machine_id,
        price_per_hour=2.5,
        checked_at="2026-12-04T12:00:00Z",
        extra={"gpu_toolkit_version": "12.4", "cpu_name": "Xeon"},
    )


def make_job(name, platform, kind, offers, notifier, error=None):
    def fetch(_kind):
        if error:
            raise error
        return offers

    return WatchJob(
        name=name,
        platform=platform,
        kinds=(kind,),
        gpu_patterns=(),
        min_free=1,
        fetch_offers=fetch,
        notifier=notifier,
    )


class SchedulerTests(unittest.TestCase):
    def test_two_jobs_events_and_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = WatchState()
            n1, n2 = FakeNotifier(), FakeNotifier()
            jobs = [
                make_job(
                    "autodl-bj",
                    "autodl",
                    "region",
                    [offer("autodl", "region", "北京B区")],
                    n1,
                ),
                make_job(
                    "gpushare-xb",
                    "gpushare",
                    "machine",
                    [offer("gpushare", "machine", "西北", "m-1")],
                    n2,
                ),
            ]
            out = io.StringIO()
            options = SchedulerOptions(
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
                json_output=True,
            )
            code = run_watch_jobs(jobs, state, options, stream=out)
            self.assertEqual(code, 0)
            self.assertEqual([e.kind for e in n1.events], ["available"])
            self.assertEqual([e.kind for e in n2.events], ["available"])
            self.assertTrue((Path(tmp) / "state.json").exists())
            payload = json.loads(out.getvalue())
            self.assertEqual(
                [job["name"] for job in payload["jobs"]],
                ["autodl-bj", "gpushare-xb"],
            )
            self.assertIn("inventory", payload)
            self.assertIn("failures", payload)

    def test_partial_failure_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            n1, n2 = FakeNotifier(), FakeNotifier()
            jobs = [
                make_job(
                    "bad",
                    "autodl",
                    "region",
                    [],
                    n1,
                    error=AdapterError("down"),
                ),
                make_job(
                    "good",
                    "gpushare",
                    "machine",
                    [offer("gpushare", "machine", "西北", "m-1")],
                    n2,
                ),
            ]
            options = SchedulerOptions(
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            code = run_watch_jobs(jobs, WatchState(), options)
            self.assertEqual(code, 0)
            self.assertEqual([e.kind for e in n1.events], ["failure"])
            self.assertEqual([e.kind for e in n2.events], ["available"])

    def test_all_failure_exit_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = [
                make_job(
                    "a",
                    "autodl",
                    "region",
                    [],
                    FakeNotifier(),
                    error=AdapterError("down"),
                ),
                make_job(
                    "b",
                    "gpushare",
                    "machine",
                    [],
                    FakeNotifier(),
                    error=AdapterError("down"),
                ),
            ]
            options = SchedulerOptions(
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            self.assertEqual(
                run_watch_jobs(jobs, WatchState(), options), 3
            )

    def test_failure_scope_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad, good = FakeNotifier(), FakeNotifier()
            jobs = [
                make_job(
                    "job-a",
                    "autodl",
                    "region",
                    [],
                    bad,
                    error=AuthFailedError("登录态失效"),
                ),
                make_job(
                    "job-b",
                    "gpushare",
                    "machine",
                    [offer("gpushare", "machine", "西北", "m-1")],
                    good,
                ),
            ]
            state = WatchState()
            options = SchedulerOptions(
                interval=30,
                jitter=0,
                once=True,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            err = io.StringIO()
            with redirect_stderr(err):
                code = run_watch_jobs(jobs, state, options)
            self.assertEqual(code, 0)
            self.assertEqual([e.kind for e in bad.events], ["failure"])
            self.assertIn("凭据失效", bad.events[0].title)
            self.assertEqual([e.kind for e in good.events], ["available"])
            self.assertIn("autodl|region|job-a", state.failures)
            self.assertNotIn("gpushare|machine|job-b", state.failures)

    def test_auth_hint_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            notifier = FakeNotifier()
            jobs = [
                make_job(
                    "job-a",
                    "autodl",
                    "region",
                    [],
                    notifier,
                    error=AuthFailedError("登录态失效"),
                )
            ]
            options = SchedulerOptions(
                interval=30,
                jitter=0,
                once=False,
                quiet=True,
                state_path=Path(tmp) / "state.json",
            )
            err = io.StringIO()
            with redirect_stderr(err):
                code = run_watch_jobs(
                    jobs,
                    WatchState(),
                    options,
                    sleeper=lambda seconds: None,
                    max_cycles=3,
                )
            self.assertEqual(code, 0)
            self.assertEqual(len(notifier.events), 1)
            self.assertEqual(err.getvalue().count("提醒:"), 1)
