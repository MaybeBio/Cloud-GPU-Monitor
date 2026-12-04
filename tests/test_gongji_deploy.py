import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.errors import TaskRejectedError, TaskUncertainError
from cloudgpu.gongji_deploy import (
    DeployBlockedError,
    NoResourceError,
    execute_deploy,
    prepare_deploy,
    reconcile_pending,
    sweep_ttl,
)
from cloudgpu.gongji_state import (
    GongjiPendingStore,
    GongjiTtlStore,
)
from cloudgpu.models import GpuOffer


def clock():
    return lambda: datetime(
        2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc
    )


def offer(price=2.5, free=1):
    return GpuOffer(
        platform="gongji",
        service_kind="region",
        gpu_model="RTX 4090 x1 (24G/16C/64G)",
        display_name="RTX 4090 x1 (24G/16C/64G)",
        description="d1",
        gpu_memory_gb=24,
        free=free,
        total=None,
        region="广东",
        price_per_hour=price,
        url="https://www.gongjiyun.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={
            "mark": {
                "mark": "mark-1",
                "resource": {
                    "gpu_name": "RTX 4090",
                    "gpu_count": 1,
                    "region": "广东",
                    "device_name": "d1",
                },
            }
        },
    )


class FakeAdapter:
    platform = "gongji"

    def __init__(self):
        self.offers = [offer()]
        self.create_error = None
        self.created = []
        self.tasks = []
        self.stopped = []

    def list_resources(self, *, min_free=1, **kwargs):
        return [
            item for item in self.offers
            if item.free >= min_free
        ]

    def create_task(self, **kwargs):
        if self.create_error:
            raise self.create_error
        self.created.append(kwargs)
        return 42

    def list_tasks(self, **kwargs):
        return list(self.tasks)

    def task_detail(self, task_id):
        return {"task_id": task_id, "status": "Running"}

    def stop_task(self, task_id):
        self.stopped.append(task_id)
        return {}


class DeployTests(unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        pending = GongjiPendingStore(
            Path(self.tmp.name) / "pending.json", clock=clock()
        )
        ttl = GongjiTtlStore(
            Path(self.tmp.name) / "ttl.json", clock=clock()
        )
        return FakeAdapter(), pending, ttl

    def prepare(self, adapter, pending, **kwargs):
        return prepare_deploy(
            adapter,
            pending,
            gpu_model="RTX 4090",
            count=1,
            image="img:tag",
            ports=[8080],
            max_hourly=5,
            clock=clock(),
            **kwargs,
        )

    def test_dry_run_does_not_write(self):
        adapter, pending, _ = self.make()
        plan = self.prepare(adapter, pending)
        self.assertEqual(plan.mark, "mark-1")
        self.assertAlmostEqual(plan.hourly_total, 2.5)
        self.assertTrue(plan.task_name.startswith("cloudgpu-"))
        self.assertEqual(pending.all(), [])
        self.assertEqual(adapter.created, [])

    def test_execute_success_writes_pending_and_ttl(self):
        adapter, pending, ttl = self.make()
        plan = self.prepare(
            adapter, pending, ttl_seconds=3600
        )
        result = execute_deploy(
            adapter, pending, ttl, plan,
            max_hourly=5, clock=clock(),
        )
        self.assertEqual(result["task_id"], 42)
        self.assertEqual(len(adapter.created), 1)
        self.assertEqual(pending.all()[0]["status"], "created")
        self.assertEqual(ttl.all()[0]["task_id"], 42)

    def test_execute_requires_cap(self):
        adapter, pending, ttl = self.make()
        plan = self.prepare(adapter, pending)
        with self.assertRaises(ValueError):
            execute_deploy(
                adapter, pending, ttl, plan,
                max_hourly=None, clock=clock(),
            )

    def test_execute_unknown_blocks(self):
        adapter, pending, ttl = self.make()
        adapter.create_error = TaskUncertainError("timeout")
        plan = self.prepare(adapter, pending)
        with self.assertRaises(TaskUncertainError):
            execute_deploy(
                adapter, pending, ttl, plan,
                max_hourly=5, clock=clock(),
            )
        self.assertEqual(pending.all()[0]["status"], "unknown")
        with self.assertRaises(DeployBlockedError):
            self.prepare(adapter, pending)

    def test_execute_rejected_terminal(self):
        adapter, pending, ttl = self.make()
        adapter.create_error = TaskRejectedError("no")
        plan = self.prepare(adapter, pending)
        with self.assertRaises(TaskRejectedError):
            execute_deploy(
                adapter, pending, ttl, plan,
                max_hourly=5, clock=clock(),
            )
        self.assertEqual(pending.all()[0]["status"], "rejected")
        self.assertEqual(pending.blocking(), [])

    def test_prepare_price_cap(self):
        adapter, pending, _ = self.make()
        adapter.offers = [offer(price=6.0)]
        with self.assertRaises(NoResourceError):
            self.prepare(adapter, pending)

    def test_execute_recheck_failure(self):
        adapter, pending, ttl = self.make()
        plan = self.prepare(adapter, pending)
        adapter.offers = [offer(free=0)]
        with self.assertRaises(NoResourceError):
            execute_deploy(
                adapter, pending, ttl, plan,
                max_hourly=5, clock=clock(),
            )
        self.assertEqual(pending.all(), [])

    def test_reconcile_by_name(self):
        adapter, pending, ttl = self.make()
        adapter.create_error = TaskUncertainError("timeout")
        plan = self.prepare(
            adapter, pending, ttl_seconds=60
        )
        with self.assertRaises(TaskUncertainError):
            execute_deploy(
                adapter, pending, ttl, plan,
                max_hourly=5, clock=clock(),
            )
        adapter.tasks = [
            {"task_id": 42, "task_name": plan.task_name, "status": "Running"}
        ]
        rows = reconcile_pending(adapter, pending, ttl)
        self.assertEqual(rows[0]["status"], "created")
        self.assertEqual(ttl.all()[0]["task_id"], 42)

    def test_ttl_sweep_dry_run_and_execute(self):
        adapter, pending, ttl = self.make()
        ttl.register(42, 1, "cloudgpu-1")
        raw = ttl.path.read_text(encoding="utf-8")
        ttl.path.write_text(
            raw.replace(
                str(int(clock()().timestamp() + 1)),
                "0",
            ),
            encoding="utf-8",
        )
        dry = sweep_ttl(adapter, ttl, execute=False)
        self.assertEqual(dry["stopped"], 0)
        self.assertEqual(adapter.stopped, [])
        result = sweep_ttl(adapter, ttl, execute=True)
        self.assertEqual(result["stopped"], 1)
        self.assertEqual(adapter.stopped, [42])
        self.assertEqual(ttl.all(), [])
