import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from cloudgpu.cli import main
from cloudgpu.errors import TaskUncertainError
from cloudgpu.gongji_state import (
    GongjiPendingStore,
    GongjiTtlStore,
)
from cloudgpu.models import GpuOffer


def make_offer():
    return GpuOffer(
        platform="gongji",
        service_kind="region",
        gpu_model="RTX 4090 x1 (24G/16C/64G)",
        display_name="RTX 4090 x1 (24G/16C/64G)",
        description="d1",
        gpu_memory_gb=24,
        free=1,
        region="广东",
        price_per_hour=2.5,
        url="https://www.gongjiyun.com",
        checked_at="2026-12-04T12:00:00Z",
        extra={
            "mark": {
                "mark": "mark-1",
                "resource": {
                    "gpu_name": "RTX 4090",
                    "gpu_count": 1,
                    "region": "广东",
                },
            }
        },
    )


class FakeGongji:
    platform = "gongji"

    def __init__(self):
        self.offers = [make_offer()]
        self.create_error = None
        self.created = []
        self.tasks = [
            {
                "task_id": 1,
                "task_name": "a",
                "status": "Running",
            }
        ]
        self.stopped = []

    def list_resources(self, *, min_free=1, **kwargs):
        return [
            item for item in self.offers
            if item.free >= min_free
        ]

    def list_tasks(self, **kwargs):
        return list(self.tasks)

    def task_detail(self, task_id):
        return {"task_id": task_id, "status": "Running"}

    def create_task(self, **kwargs):
        if self.create_error:
            raise self.create_error
        self.created.append(kwargs)
        return 42

    def pause_task(self, task_id):
        return {}

    def recover_task(self, task_id):
        return {}

    def stop_task(self, task_id):
        self.stopped.append(task_id)
        return {}


def run_cli(argv, adapter, env):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter, env=env)
    return code, out.getvalue(), err.getvalue()


class GongjiInstanceCliTests(unittest.TestCase):
    def make(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pending_path = (
            Path(self.tmp.name) / "pending.json"
        )
        self.ttl_path = Path(self.tmp.name) / "ttl.json"
        self.env = {
            "CLOUDGPU_GONGJI_PENDING_DB": str(
                self.pending_path
            ),
            "CLOUDGPU_GONGJI_TTL_DB": str(self.ttl_path),
        }
        return FakeGongji()

    def deploy_args(self, *extra):
        return [
            "gongji", "deploy",
            "--gpu", "RTX 4090",
            "--count", "1",
            "--image", "img:tag",
            "--max-hourly", "5",
            *extra,
        ]

    def test_tasks_json(self):
        fake = self.make()
        code, out, _ = run_cli(
            ["gongji", "tasks", "--json"], fake, self.env
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out)["tasks"][0]["task_id"], 1
        )

    def test_deploy_dry_run(self):
        fake = self.make()
        code, out, _ = run_cli(
            self.deploy_args(), fake, self.env
        )
        self.assertEqual(code, 0)
        self.assertIn("dry-run", out)
        self.assertEqual(fake.created, [])
        self.assertEqual(
            GongjiPendingStore(self.pending_path).all(), []
        )

    def test_deploy_execute(self):
        fake = self.make()
        code, out, _ = run_cli(
            self.deploy_args(
                "--ttl", "3600", "--execute", "--json"
            ),
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["task_id"], 42)
        self.assertEqual(len(fake.created), 1)
        self.assertEqual(
            GongjiPendingStore(self.pending_path).all()[0][
                "status"
            ],
            "created",
        )
        self.assertEqual(
            GongjiTtlStore(self.ttl_path).all()[0]["task_id"],
            42,
        )

    def test_deploy_requires_max(self):
        fake = self.make()
        code, _, err = run_cli(
            [
                "gongji", "deploy",
                "--gpu", "RTX 4090",
                "--image", "img:tag",
                "--execute",
            ],
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("--max-hourly", err)

    def test_deploy_unknown_exit_four(self):
        fake = self.make()
        fake.create_error = TaskUncertainError("timeout")
        code, _, err = run_cli(
            self.deploy_args("--execute"),
            fake,
            self.env,
        )
        self.assertEqual(code, 4)
        self.assertIn("结果未知", err)
        self.assertEqual(
            GongjiPendingStore(self.pending_path).all()[0][
                "status"
            ],
            "unknown",
        )

    def test_pause_resume_stop(self):
        fake = self.make()
        for action in ("pause", "resume"):
            code, _, _ = run_cli(
                ["gongji", action, "1"], fake, self.env
            )
            self.assertEqual(code, 0)
        code, _, _ = run_cli(
            ["gongji", "stop", "1", "--force"],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        self.assertEqual(fake.stopped, [1])

    def test_stop_json_requires_force(self):
        fake = self.make()
        code, _, err = run_cli(
            ["gongji", "stop", "1", "--json"],
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("--force", err)

    def test_tasks_reconcile(self):
        fake = self.make()
        fake.create_error = TaskUncertainError("timeout")
        code, _, _ = run_cli(
            self.deploy_args(
                "--ttl", "60", "--execute", "--json"
            ),
            fake,
            self.env,
        )
        self.assertEqual(code, 4)
        order = GongjiPendingStore(
            self.pending_path
        ).all()[0]
        fake.tasks = [
            {
                "task_id": 42,
                "task_name": order["name"],
                "status": "Running",
            }
        ]
        code, out, _ = run_cli(
            ["gongji", "tasks", "--reconcile", "--json"],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["pending"][0]["status"], "created")
        self.assertEqual(
            GongjiTtlStore(self.ttl_path).all()[0]["task_id"],
            42,
        )

    def test_stop_noninteractive_requires_force(self):
        fake = self.make()
        code, _, err = run_cli(
            ["gongji", "stop", "1"], fake, self.env
        )
        self.assertEqual(code, 2)
        self.assertIn("--force", err)

    def test_tasks_resolve_not_created(self):
        fake = self.make()
        fake.create_error = TaskUncertainError("timeout")
        code, _, _ = run_cli(
            self.deploy_args("--execute"),
            fake,
            self.env,
        )
        self.assertEqual(code, 4)
        name = GongjiPendingStore(
            self.pending_path
        ).all()[0]["name"]
        code, out, _ = run_cli(
            [
                "gongji", "tasks",
                "--resolve", name, "--not-created",
                "--json",
            ],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(
            payload["pending"][0]["status"], "not_created"
        )

    def test_tasks_resolve_requires_flag(self):
        fake = self.make()
        code, _, err = run_cli(
            ["gongji", "tasks", "--resolve", "x"],
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("--not-created", err)

    def test_ttl_sweep_dry_run_and_execute(self):
        fake = self.make()
        ttl = GongjiTtlStore(self.ttl_path)
        ttl.register(42, 1, "cloudgpu-1")
        raw = json.loads(self.ttl_path.read_text(encoding="utf-8"))
        raw["entries"]["42"]["expire_at"] = 0
        self.ttl_path.write_text(
            json.dumps(raw), encoding="utf-8"
        )
        code, out, _ = run_cli(
            ["gongji", "ttl", "sweep", "--json"],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out)["stopped"], 0
        )
        self.assertEqual(fake.stopped, [])
        code, out, _ = run_cli(
            [
                "gongji", "ttl", "sweep",
                "--execute", "--json",
            ],
            fake,
            self.env,
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out)["stopped"], 1
        )
        self.assertEqual(fake.stopped, [42])
