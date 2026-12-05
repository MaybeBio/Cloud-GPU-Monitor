import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import cloudgpu.cli as cli_module
from cloudgpu import grab as grab_module
from cloudgpu.adapters.autodl import AutoDLImage, AutoDLQuote
from cloudgpu.cli import main
from cloudgpu.errors import AuthFailedError, AuthRequiredError
from cloudgpu.grab_store import GrabRun, GrabStore
from cloudgpu.lock import FileLock
from cloudgpu.models import AdapterCapabilities, GpuOffer
from cloudgpu.orders import OrderStore


def make_offer(machine_id="m-1", free=2):
    return GpuOffer(
        platform="autodl",
        service_kind="machine",
        gpu_model="RTX 4090",
        display_name="RTX 4090",
        description="",
        gpu_memory_gb=24,
        free=free,
        total=8,
        region="西北B区",
        machine_id=machine_id,
        price_per_hour=2.5,
        charge_type="payg",
        url="https://www.autodl.com/market/list",
        checked_at="2026-12-04T12:00:00Z",
        extra={"highest_cuda_version": "12.8"},
    )


class FakeAutoDL:
    platform = "autodl"
    capabilities = AdapterCapabilities(
        read_only=False, purchase=True
    )

    def __init__(self):
        self.images = [
            AutoDLImage(
                "base:img",
                "PyTorch",
                "base",
                "img",
                "12.4",
                "x86",
                "nvidia",
                {},
            )
        ]
        self.candidates = [make_offer()]
        self.quote = AutoDLQuote({"origin_price": 4200}, 4.2)
        self.created = []

    def list_images(self, *, gpu_model):
        return list(self.images)

    def search_candidates(
        self,
        *,
        gpu_model,
        count,
        region=None,
        machine_ids=(),
        min_vram_gb=None,
        min_ram_gb=None,
        min_cuda=None,
        max_card_price=None,
    ):
        return [
            item
            for item in self.candidates
            if item.free >= count
            and (not machine_ids or item.machine_id in machine_ids)
        ]

    def preview_order(self, *, machine_id, count):
        return self.quote

    def create_payg_order(self, **kwargs):
        self.created.append(kwargs)
        return "u-1"


def machine_config(grab=None, **extra):
    target = {
        "name": "a",
        "platform": "autodl",
        "scope": "machine",
        "region": "西北B区",
        "gpu": "RTX 4090",
    }
    target.update(extra)
    if grab is not None:
        target["grab"] = grab
    return {"targets": [target]}


def region_config():
    return {
        "targets": [
            {
                "name": "a",
                "platform": "autodl",
                "gpu": "RTX 4090",
                "region": "西北B区",
            }
        ]
    }


def run_cli(argv, adapter, env):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter, env=env)
    return code, out.getvalue(), err.getvalue()


class RecordingNotifier:
    name = "recording"

    def __init__(self):
        self.events = []

    def send(self, event):
        self.events.append(event)


class GrabCliTests(unittest.TestCase):
    def make(self, config):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.config = self.dir / "config.json"
        self.config.write_text(
            json.dumps(config), encoding="utf-8"
        )
        self.db = self.dir / "orders.db"
        self.grab_db = self.dir / "grab.db"
        self.env = {
            "CLOUDGPU_ORDERS_DB": str(self.db),
            "CLOUDGPU_GRAB_DB": str(self.grab_db),
            "CLOUDGPU_GRAB_LOCK": str(self.dir / "grab.lock"),
        }
        return FakeAutoDL()

    def args(self, *extra):
        return [
            "grab",
            "--config", str(self.config),
            "--target", "a",
            *extra,
        ]

    def test_plan_mode_does_not_write_orders_or_grab_state(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        code, out, _ = run_cli(
            self.args(), fake, self.env
        )
        self.assertEqual(code, 0)
        self.assertIn("plan", out)
        self.assertEqual(fake.created, [])
        self.assertEqual(OrderStore(self.db).all(), [])
        self.assertIsNone(GrabStore(self.grab_db).load("a"))

    def test_plan_mode_reports_candidate(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        code, out, _ = run_cli(
            self.args(), fake, self.env
        )
        self.assertEqual(code, 0)
        self.assertIn("m-1", out)
        self.assertIn("base:img", out)

    def test_plan_cli_overrides(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        code, out, _ = run_cli(
            self.args(
                "--count", "2",
                "--max-hourly", "6",
                "--max-attempts", "3",
                "--interval", "20",
                "--deadline", "2999-01-01T00:00:00Z",
            ),
            fake,
            self.env,
        )
        self.assertEqual(code, 0, out)
        self.assertIn("2", out)
        self.assertIn("2999-01-01", out)

    def test_plan_requires_machine_scope(self):
        fake = self.make(region_config())
        code, _, err = run_cli(
            self.args("--image", "base:img"),
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("机器级", err)
        self.assertEqual(fake.created, [])
        self.assertFalse(self.db.exists())

    def test_no_candidate_exit_three(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        fake.candidates = []
        code, _, err = run_cli(
            self.args(), fake, self.env
        )
        self.assertEqual(code, 3)
        self.assertIn("候选", err)

    def test_shadow_runs_readonly_loop(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        real = grab_module.run_shadow

        def bounded(*args, **kwargs):
            kwargs["sleeper"] = lambda seconds: None
            kwargs["max_cycles"] = 2
            return real(*args, **kwargs)

        with mock.patch.object(
            cli_module, "run_shadow", side_effect=bounded
        ):
            code, out, err = run_cli(
                self.args("--shadow"), fake, self.env
            )
        self.assertEqual(code, 0, err)
        self.assertIn("m-1", out)
        self.assertEqual(fake.created, [])
        self.assertEqual(OrderStore(self.db).all(), [])
        row = GrabStore(self.grab_db).load("a")
        self.assertEqual(row.phase, "waiting")
        self.assertEqual(row.attempts, 0)
        self.assertEqual(row.last_machine, "m-1")

    def test_execute_builds_target_specific_notifier(self):
        config = machine_config(
            grab={"image": "base:img", "max_hourly": 5},
            notify=["terminal"],
        )
        config["notify"] = ["serverchan"]
        fake = self.make(config)
        notifier = RecordingNotifier()
        seen = {}

        def fake_build(names, **kwargs):
            seen["names"] = tuple(names)
            return [notifier]

        with mock.patch.object(
            cli_module, "build_notifiers", side_effect=fake_build
        ), mock.patch.object(
            cli_module, "run_execute", return_value=0
        ) as run_execute:
            code, _, err = run_cli(
                self.args(
                    "--execute", "--max-attempts", "1"
                ),
                fake,
                self.env,
            )
        self.assertEqual(code, 0, err)
        self.assertEqual(seen["names"], ("terminal",))
        self.assertIsNotNone(
            run_execute.call_args.kwargs["notifier"]
        )

    def test_execute_falls_back_to_config_notify(self):
        config = machine_config(
            grab={"image": "base:img", "max_hourly": 5}
        )
        config["notify"] = ["wxpusher"]
        fake = self.make(config)
        seen = {}

        def fake_build(names, **kwargs):
            seen["names"] = tuple(names)
            return []

        with mock.patch.object(
            cli_module, "build_notifiers", side_effect=fake_build
        ), mock.patch.object(
            cli_module, "run_execute", return_value=0
        ):
            code, _, err = run_cli(
                self.args(
                    "--execute", "--max-attempts", "1"
                ),
                fake,
                self.env,
            )
        self.assertEqual(code, 0, err)
        self.assertEqual(seen["names"], ("wxpusher",))

    def test_plan_does_not_build_notifier(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        with mock.patch.object(
            cli_module, "build_notifiers"
        ) as build:
            code, _, err = run_cli(
                self.args(), fake, self.env
            )
        self.assertEqual(code, 0, err)
        build.assert_not_called()

    def test_plan_auth_failure_exit_five(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )

        def fail(*args, **kwargs):
            raise AuthFailedError("expired")

        fake.search_candidates = fail
        code, _, _ = run_cli(
            self.args(), fake, self.env
        )
        self.assertEqual(code, 5)

    def test_shadow_auth_failure_exit_five(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )

        def fail(*args, **kwargs):
            raise AuthFailedError("expired")

        fake.search_candidates = fail
        code, _, err = run_cli(
            self.args("--shadow"), fake, self.env
        )
        self.assertEqual(code, 5)
        self.assertIn("token", err)
        self.assertNotIn("expired", err)

    def test_shadow_auth_required_exit_two(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )

        def fail(*args, **kwargs):
            raise AuthRequiredError("缺少 AutoDL token")

        fake.list_images = fail
        code, _, err = run_cli(
            self.args("--shadow"), fake, self.env
        )
        self.assertEqual(code, 2)
        self.assertIn("token", err)
        self.assertIn("提醒", err)
        self.assertEqual(fake.created, [])

    def test_execute_requires_attempt_cap(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        code, _, err = run_cli(
            self.args("--execute"), fake, self.env
        )
        self.assertEqual(code, 2)
        self.assertIn("--max-attempts", err)
        self.assertEqual(fake.created, [])

    def test_execute_expired_deadline_exit_two(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        code, _, err = run_cli(
            self.args(
                "--execute",
                "--max-attempts", "1",
                "--deadline", "2020-01-01T00:00:00Z",
            ),
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("过期", err)
        self.assertEqual(fake.created, [])

    def test_corrupt_grab_db_exit_two(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        Path(self.grab_db).write_bytes(b"not a sqlite database")
        code, _, err = run_cli(
            self.args("--execute", "--max-attempts", "1"),
            fake,
            self.env,
        )
        self.assertEqual(code, 2)
        self.assertIn("损坏", err)
        self.assertEqual(fake.created, [])

    def test_shadow_lock_held_exit_four(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        lock = Path(self.env["CLOUDGPU_GRAB_LOCK"])
        with FileLock(lock):
            code, _, err = run_cli(
                self.args("--shadow"), fake, self.env
            )
        self.assertEqual(code, 4)
        self.assertEqual(fake.created, [])
        self.assertIsNone(GrabStore(self.grab_db).load("a"))

    def test_execute_submits_once(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        code, _, err = run_cli(
            self.args("--execute", "--max-attempts", "1"),
            fake,
            self.env,
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(len(fake.created), 1)
        rows = OrderStore(self.db).all()
        self.assertEqual(rows[0]["status"], "created")
        self.assertEqual(
            GrabStore(self.grab_db).load("a").phase, "success"
        )

    def test_shadow_and_execute_are_mutually_exclusive(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main(
                    self.args("--shadow", "--execute"),
                    adapter=fake,
                    env=self.env,
                )


    def test_grab_reset_refuses_blocking_order(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        orders = OrderStore(self.db)
        order_id = orders.create_intent(
            instance_name="grab-old",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        GrabStore(self.grab_db).save(
            GrabRun(
                target="a",
                phase="submitting",
                instance_name="grab-old",
                order_id=order_id,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        code, _, err = run_cli(
            self.args("reset"), fake, self.env
        )
        self.assertEqual(code, 4)
        self.assertIn("关联订单", err)
        self.assertIsNotNone(GrabStore(self.grab_db).load("a"))
        self.assertEqual(len(OrderStore(self.db).all()), 1)

    def test_grab_reset_refuses_created_order(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        orders = OrderStore(self.db)
        order_id = orders.create_intent(
            instance_name="grab-done",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        orders.mark_created(order_id, "u-1")
        GrabStore(self.grab_db).save(
            GrabRun(
                target="a",
                phase="success",
                instance_name="grab-done",
                order_id=order_id,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        code, _, err = run_cli(
            self.args("reset"), fake, self.env
        )
        self.assertEqual(code, 4)
        self.assertIn("关联订单", err)
        self.assertIsNotNone(GrabStore(self.grab_db).load("a"))
        self.assertEqual(len(OrderStore(self.db).all()), 1)

    def test_grab_reset_refuses_when_lock_held(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        lock = Path(self.env["CLOUDGPU_GRAB_LOCK"])
        GrabStore(self.grab_db).save(
            GrabRun(
                target="a",
                phase="submitting",
                instance_name="grab-x",
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        with FileLock(lock):
            code, _, err = run_cli(
                self.args("reset"), fake, self.env
            )
        self.assertEqual(code, 4)
        self.assertIn("另一个监控进程", err)
        self.assertIsNotNone(GrabStore(self.grab_db).load("a"))

    def test_grab_reset_allows_definitive_non_creation(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        orders = OrderStore(self.db)
        order_id = orders.create_intent(
            instance_name="grab-sold",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        orders.mark_status(order_id, "sold_out", "sold")
        GrabStore(self.grab_db).save(
            GrabRun(
                target="a",
                phase="review",
                instance_name="grab-sold",
                order_id=order_id,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        code, _, err = run_cli(
            self.args("reset"), fake, self.env
        )
        self.assertEqual(code, 0, err)
        self.assertIsNone(GrabStore(self.grab_db).load("a"))
        rows = OrderStore(self.db).all()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "sold_out")

    def test_grab_reset_refuses_unknown_order(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        orders = OrderStore(self.db)
        order_id = orders.create_intent(
            instance_name="grab-unknown",
            machine_id="m-1",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        order = orders.get(order_id)
        orders.mark_status(order_id, "unknown", order["error"])
        GrabStore(self.grab_db).save(
            GrabRun(
                target="a",
                phase="review",
                instance_name="grab-unknown",
                order_id=order_id,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        code, _, err = run_cli(
            self.args("reset"), fake, self.env
        )
        self.assertEqual(code, 4)
        self.assertIn("关联订单", err)
        self.assertIsNotNone(GrabStore(self.grab_db).load("a"))

    def test_grab_reset_clears_when_no_matching_order(self):
        fake = self.make(
            machine_config(
                grab={"image": "base:img", "max_hourly": 5}
            )
        )
        GrabStore(self.grab_db).save(
            GrabRun(
                target="a",
                phase="review",
                instance_name="grab-x",
                order_id=None,
                image_id="base:img",
                count=1,
                max_hourly=5.0,
                attempts=1,
                consecutive_errors=0,
                last_machine="m-1",
                last_price=4.2,
                message="",
                created_at="2026-12-05T00:00:00Z",
                updated_at="2026-12-05T00:00:00Z",
            )
        )
        orders = OrderStore(self.db)
        unrelated_id = orders.create_intent(
            instance_name="other-order",
            machine_id="m-9",
            gpu_model="RTX 4090",
            gpu_count=1,
            image_id="base:img",
            hourly_total=4.2,
        )
        orders.mark_created(unrelated_id, "u-9")
        code, _, _ = run_cli(
            self.args("reset"), fake, self.env
        )
        self.assertEqual(code, 0)
        self.assertIsNone(GrabStore(self.grab_db).load("a"))
        rows = OrderStore(self.db).all()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["instance_name"], "other-order")


if __name__ == "__main__":
    unittest.main()
