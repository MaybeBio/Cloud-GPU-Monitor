import copy
import json
import tempfile
import unittest
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from cloudgpu.adapters.gongji import (
    GongjiAdapter,
    _http_json,
)
from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
    TaskNotFoundError,
    TaskRejectedError,
    TaskUncertainError,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture():
    return json.loads(
        (FIXTURES / "gongji_resources.json").read_text(encoding="utf-8")
    )


def make_adapter(payload, token="tok"):
    calls = []

    def fetch(method, url, headers, body, timeout):
        calls.append((method, url, headers, body, timeout))
        if isinstance(payload, Exception):
            raise payload
        return payload

    adapter = GongjiAdapter(
        token=token,
        fetch=fetch,
        env={},
        clock=lambda: datetime(2026, 12, 4, tzinfo=timezone.utc),
    )
    return adapter, calls


class CapabilityTests(unittest.TestCase):
    def test_declares_purchase_instances_stop_and_ttl(self):
        caps = GongjiAdapter(token="x").capabilities
        self.assertFalse(caps.read_only)
        self.assertTrue(caps.purchase)
        self.assertTrue(caps.instances)
        self.assertTrue(caps.stop)
        self.assertTrue(caps.ttl)


class TokenTests(unittest.TestCase):
    def test_token_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gongji.token"
            path.write_text("file-token\n", encoding="utf-8")
            explicit = GongjiAdapter(
                token="explicit",
                env={"CLOUDGPU_GONGJI_TOKEN": "env"},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(explicit._resolve_token(), "explicit")
            from_env = GongjiAdapter(
                token=None,
                env={"CLOUDGPU_GONGJI_TOKEN": "env"},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(from_env._resolve_token(), "env")
            from_file = GongjiAdapter(
                token=None,
                env={},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(from_file._resolve_token(), "file-token")

    def test_missing_token_raises_with_instructions(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = GongjiAdapter(
                token=None,
                env={},
                token_file=Path(tmp) / "absent.token",
                fetch=lambda *a: {},
            )
            with self.assertRaises(AuthRequiredError) as ctx:
                adapter.require_token()
            text = str(ctx.exception)
            self.assertIn("gongjiyun.com", text)
            self.assertIn("API 密钥", text)
            self.assertIn("absent.token", text)
            self.assertIn("CLOUDGPU_GONGJI_TOKEN", text)


class ResponseTests(unittest.TestCase):
    def test_http_401_and_403_map_auth_failed(self):
        for code in (401, 403):
            class FakeOpener:
                def open(self, request, timeout):
                    raise urllib.error.HTTPError(
                        request.full_url, code, "error", {}, None
                    )

            with self.subTest(code=code):
                with patch(
                    "cloudgpu.adapters.gongji.urllib.request.build_opener",
                    return_value=FakeOpener(),
                ):
                    with self.assertRaises(AuthFailedError):
                        _http_json(
                            "GET",
                            "https://openapi.suanli.cn/x",
                            {},
                            None,
                            1,
                        )

    def test_business_error_raises_adapter_error(self):
        adapter, _ = make_adapter(
            {"code": "5000", "message": "boom"}
        )
        with self.assertRaises(AdapterError):
            adapter.list_resources()

    def test_token_message_raises_auth_failed(self):
        adapter, _ = make_adapter(
            {"code": "5000", "message": "token expired"}
        )
        with self.assertRaises(AuthFailedError):
            adapter.list_resources()

    def test_missing_results_raises(self):
        adapter, _ = make_adapter(
            {"code": "0000", "data": {}}
        )
        with self.assertRaises(AdapterError):
            adapter.list_resources()


class ParseTests(unittest.TestCase):
    def test_parses_fixture(self):
        adapter, _ = make_adapter(load_fixture())
        offers = adapter.list_resources(min_free=0)
        self.assertEqual(len(offers), 3)
        gd = next(
            o for o in offers if o.region == "广东" and o.gpu_model.startswith("4090")
        )
        self.assertEqual(gd.gpu_model, "4090 x1 (24G/16C/64G)")
        self.assertEqual(gd.free, 3)
        self.assertIsNone(gd.total)
        self.assertEqual(gd.gpu_memory_gb, 24)
        self.assertAlmostEqual(gd.price_per_hour, 2.52)
        bj = next(
            o for o in offers if o.region == "北京" and o.gpu_model.startswith("4090")
        )
        self.assertEqual(bj.free, 0)
        self.assertAlmostEqual(bj.price_per_hour, 3.24)
        a100 = next(o for o in offers if o.gpu_model.startswith("A100"))
        self.assertEqual(a100.gpu_model, "A100 x8 (80G/128C/1024G)")
        self.assertAlmostEqual(a100.price_per_hour, 16.2)

    def test_extra_fields(self):
        adapter, _ = make_adapter(load_fixture())
        offer = next(
            o for o in adapter.list_resources(min_free=0)
            if o.region == "广东" and o.gpu_model.startswith("4090")
        )
        extra = offer.extra
        self.assertEqual(extra["gpu_count"], 1)
        self.assertEqual(extra["gpu_memory_mb"], 24576)
        self.assertEqual(extra["cpu_cores"], 16)
        self.assertEqual(extra["memory_mb"], 65536)
        self.assertEqual(extra["memory_gb"], 64)
        self.assertAlmostEqual(extra["ram_per_gpu_gb"], 64)
        self.assertEqual(extra["region_code"], "gd")
        self.assertEqual(extra["mark"], {"mark": "4090-gd"})

    def test_zero_inventory_excluded_by_default(self):
        adapter, _ = make_adapter(load_fixture())
        offers = adapter.list_resources()
        self.assertFalse(
            any(o.region == "北京" and o.gpu_model.startswith("4090") for o in offers)
        )
        self.assertEqual(len(offers), 2)

    def test_dirty_device_or_region_raises(self):
        cases = []
        missing_name = load_fixture()
        missing_name["data"]["results"][0].pop("gpu_name")
        cases.append(missing_name)
        bad_count = load_fixture()
        bad_count["data"]["results"][0]["gpu_count"] = "abc"
        cases.append(bad_count)
        bad_inventory = load_fixture()
        bad_inventory["data"]["results"][0]["regions"][0]["inventory"] = "abc"
        cases.append(bad_inventory)
        bad_price = load_fixture()
        bad_price["data"]["results"][0]["regions"][0]["price"] = "abc"
        cases.append(bad_price)
        for payload in cases:
            with self.subTest(payload=payload):
                adapter, _ = make_adapter(payload)
                with self.assertRaises(AdapterError):
                    adapter.list_resources(min_free=0)


class FilterTests(unittest.TestCase):
    def test_filters_gpu_region_min_free(self):
        adapter, _ = make_adapter(load_fixture())
        offers = adapter.list_resources(gpu_model="A100", region="北京")
        self.assertEqual(len(offers), 1)
        self.assertTrue(offers[0].gpu_model.startswith("A100"))
        offers = adapter.list_resources(min_free=2)
        self.assertTrue(all(o.free >= 2 for o in offers))

    def test_max_price_excludes_missing_price(self):
        payload = load_fixture()
        region = payload["data"]["results"][0]["regions"][0]
        region["price"] = None
        region["discount_price"] = None
        adapter, _ = make_adapter(payload)
        offers = adapter.list_resources(min_free=0, max_price=100)
        self.assertFalse(
            any(o.region == "广东" and o.gpu_model.startswith("4090") for o in offers)
        )
        # 无 max_price 时仍保留，价格未知
        offers = adapter.list_resources(min_free=0)
        unknown = next(
            o for o in offers if o.region == "广东" and o.gpu_model.startswith("4090")
        )
        self.assertIsNone(unknown.price_per_hour)

    def test_min_vram_and_ram(self):
        adapter, _ = make_adapter(load_fixture())
        offers = adapter.list_resources(min_vram_gb=40, min_ram_gb=100)
        self.assertEqual(len(offers), 1)
        self.assertTrue(offers[0].gpu_model.startswith("A100"))

    def test_models_and_regions(self):
        adapter, _ = make_adapter(load_fixture())
        models = adapter.list_models()
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0]["name"], "4090 x1 (24G/16C/64G)")
        self.assertEqual(models[0]["count"], 2)
        self.assertAlmostEqual(models[0]["min_price"], 2.52)
        regions = adapter.list_regions()
        self.assertEqual(
            regions,
            [
                {"name": "北京", "count": 2},
                {"name": "广东", "count": 1},
            ],
        )


class ValidationTests(unittest.TestCase):
    def test_non_dict_result_raises(self):
        adapter, _ = make_adapter(
            {"code": "0000", "data": {"results": ["oops"]}}
        )
        with self.assertRaises(AdapterError):
            adapter.list_resources(min_free=0)

    def test_non_finite_price_raises(self):
        for bad in ("nan", "inf", "-inf"):
            with self.subTest(bad=bad):
                payload = load_fixture()
                region = payload["data"]["results"][0]["regions"][0]
                region["price"] = bad
                region["discount_price"] = None
                adapter, _ = make_adapter(payload)
                with self.assertRaises(AdapterError):
                    adapter.list_resources(min_free=0)

    def test_zero_or_empty_discount_falls_back(self):
        for bad in (0, "", False):
            with self.subTest(discount=bad):
                payload = load_fixture()
                region = payload["data"]["results"][0]["regions"][0]
                region["discount_price"] = bad
                region["price"] = 900
                adapter, _ = make_adapter(payload)
                offer = next(
                    o for o in adapter.list_resources(min_free=0)
                    if o.region == "广东"
                    and o.gpu_model.startswith("4090")
                )
                self.assertAlmostEqual(offer.price_per_hour, 3.24)

    def test_invalid_discount_raises(self):
        payload = load_fixture()
        region = payload["data"]["results"][0]["regions"][0]
        region["discount_price"] = "abc"
        adapter, _ = make_adapter(payload)
        with self.assertRaises(AdapterError):
            adapter.list_resources(min_free=0)

    def test_duplicate_rows_merged(self):
        payload = load_fixture()
        device = payload["data"]["results"][0]
        duplicate = copy.deepcopy(device)
        duplicate["regions"].append(
            copy.deepcopy(device["regions"][0])
        )
        payload["data"]["results"] = [device, duplicate]
        adapter, _ = make_adapter(payload)
        offers = adapter.list_resources(min_free=0)
        self.assertEqual(len(offers), 2)
        models = adapter.list_models()
        self.assertEqual(models[0]["count"], 2)

    def test_same_gpu_variants_have_distinct_labels(self):
        payload = load_fixture()
        first = payload["data"]["results"][0]
        first["regions"] = [first["regions"][0]]
        second = copy.deepcopy(first)
        second["cpu_cores"] = 32
        second["memory"] = 131072
        payload["data"]["results"] = [first, second]
        adapter, _ = make_adapter(payload)
        labels = {
            offer.gpu_model
            for offer in adapter.list_resources(min_free=0)
        }
        self.assertEqual(len(labels), 2)
        self.assertTrue(any("16C/64G" in label for label in labels))
        self.assertTrue(any("32C/128G" in label for label in labels))


class FakeSigningKey:
    def __init__(self):
        self.calls = []
        self.signature = b"sig"

    def sign(self, data, padding, hash_obj):
        self.calls.append(data)
        return self.signature


def routed_adapter(routes, token="tok", private_key=None):
    calls = []

    def fetch(method, url, headers, body, timeout):
        calls.append((method, url, headers, body, timeout))
        path = url.split("https://openapi.suanli.cn", 1)[1]
        path = path.split("?", 1)[0]
        response = routes[path]
        if isinstance(response, list):
            response = response.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    adapter = GongjiAdapter(
        token=token,
        private_key=private_key,
        fetch=fetch,
        env={},
        clock=lambda: datetime(2026, 12, 4, tzinfo=timezone.utc),
    )
    return adapter, calls


class GongjiAuthTests(unittest.TestCase):
    def test_simple_token_headers(self):
        adapter, calls = routed_adapter(
            {
                "/api/deployment/task/search": {
                    "code": "0000",
                    "data": {"results": []},
                }
            }
        )
        adapter.list_tasks()
        headers = calls[0][2]
        self.assertEqual(headers["token"], "tok")
        self.assertEqual(headers["version"], "1.0.0")
        self.assertNotIn("sign_str", headers)

    def test_rsa_headers(self):
        key = FakeSigningKey()
        adapter, calls = routed_adapter(
            {
                "/api/deployment/task/search": {
                    "code": "0000",
                    "data": {"results": []},
                }
            },
            private_key=key,
        )
        adapter.list_tasks()
        headers = calls[0][2]
        self.assertEqual(headers["sign_str"], "c2ln")
        signed = key.calls[0].decode()
        self.assertIn("tok", signed)
        self.assertIn("1.0.0", signed)


class GongjiTaskTests(unittest.TestCase):
    def test_list_tasks_paginates_and_dedupes(self):
        routes = {
            "/api/deployment/task/search": [
                {
                    "code": "0000",
                    "data": {
                        "results": [
                            {"task_id": 1, "task_name": "a", "status": "Running"},
                            {"task_id": 2, "task_name": "b", "status": "Pending"},
                        ]
                    },
                },
                {
                    "code": "0000",
                    "data": {
                        "results": [
                            {"task_id": 2, "task_name": "b", "status": "Pending"},
                            {"task_id": 3, "task_name": "c", "status": "End"},
                        ]
                    },
                },
                {"code": "0000", "data": {"results": []}},
            ]
        }
        adapter, calls = routed_adapter(routes)
        rows = adapter.list_tasks(page_size=2)
        self.assertEqual([row["task_id"] for row in rows], [1, 2, 3])
        self.assertEqual(len(calls), 3)

    def test_task_detail(self):
        adapter, _ = routed_adapter(
            {
                "/api/deployment/task/detail": {
                    "code": "0000",
                    "data": {"task_id": 1, "task_name": "a"},
                }
            }
        )
        self.assertEqual(adapter.task_detail(1)["task_name"], "a")

    def test_create_task_payload_and_id(self):
        adapter, calls = routed_adapter(
            {
                "/api/deployment/task/create": {
                    "code": "0000",
                    "data": {"task_id": 42},
                }
            }
        )
        task_id = adapter.create_task(
            task_name="cloudgpu-1",
            image="img:tag",
            ports=[8080, 6006],
            mark="mark-1",
            resource={
                "gpu_name": "RTX 4090",
                "gpu_count": 1,
                "region": "广东",
                "device_name": "d1",
            },
        )
        self.assertEqual(task_id, 42)
        body = calls[0][3]
        self.assertEqual(body["task_type"], "Deployment")
        self.assertEqual(body["task_name"], "cloudgpu-1")
        self.assertEqual(body["points"], 1)
        resource = body["resources"][0]
        self.assertEqual(resource["mark"], "mark-1")
        self.assertEqual(resource["resource"]["gpu_name"], "RTX 4090")
        service = body["services"][0]
        self.assertEqual(service["service_image"], "img:tag")
        self.assertEqual(
            service["remote_ports"],
            [{"service_port": 8080}, {"service_port": 6006}],
        )

    def test_create_rejected(self):
        adapter, _ = routed_adapter(
            {
                "/api/deployment/task/create": {
                    "code": "4001",
                    "message": "no resource",
                }
            }
        )
        with self.assertRaises(TaskRejectedError):
            adapter.create_task(
                task_name="x", image="img", ports=[8080],
                mark="m", resource={},
            )

    def test_create_uncertain(self):
        adapter, _ = routed_adapter(
            {
                "/api/deployment/task/create": TimeoutError("timeout")
            }
        )
        with self.assertRaises(TaskUncertainError):
            adapter.create_task(
                task_name="x", image="img", ports=[8080],
                mark="m", resource={},
            )

    def test_create_missing_task_id(self):
        adapter, _ = routed_adapter(
            {
                "/api/deployment/task/create": {
                    "code": "0000",
                    "data": {},
                }
            }
        )
        with self.assertRaises(TaskUncertainError):
            adapter.create_task(
                task_name="x", image="img", ports=[8080],
                mark="m", resource={},
            )

    def test_lifecycle_calls(self):
        routes = {
            "/api/deployment/task/pause": {"code": "0000", "data": {}},
            "/api/deployment/task/recover": {"code": "0000", "data": {}},
            "/api/deployment/task/stop": {"code": "0000", "data": {}},
        }
        adapter, calls = routed_adapter(routes)
        adapter.pause_task(1)
        adapter.recover_task(1)
        adapter.stop_task(1)
        self.assertEqual(
            [call[3] for call in calls],
            [
                {"task_id": 1},
                {"task_id": 1},
                {"task_id": 1},
            ],
        )


    def test_task_detail_missing_data(self):
        adapter, _ = routed_adapter(
            {
                "/api/deployment/task/detail": {
                    "code": "0000",
                    "data": {},
                }
            }
        )
        with self.assertRaises(TaskNotFoundError):
            adapter.task_detail(1)

    def test_create_non_json_is_uncertain(self):
        adapter, _ = routed_adapter(
            {"/api/deployment/task/create": "not-json"}
        )
        with self.assertRaises(TaskUncertainError):
            adapter.create_task(
                task_name="x", image="img", ports=[8080],
                mark="m", resource={},
            )

    def test_signature_body_matches_transmitted(self):
        key = FakeSigningKey()
        adapter, calls = routed_adapter(
            {
                "/api/deployment/task/create": {
                    "code": "0000",
                    "data": {"task_id": 42},
                }
            },
            private_key=key,
        )
        adapter.create_task(
            task_name="x", image="img", ports=[8080],
            mark="m", resource={"gpu_count": 1},
        )
        signed = key.calls[0].decode().split("\n", 4)[4]
        transmitted = json.dumps(
            calls[0][3],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self.assertEqual(signed, transmitted)
