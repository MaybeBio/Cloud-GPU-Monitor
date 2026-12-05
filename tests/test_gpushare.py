import base64
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from cloudgpu.adapters.gpushare import (
    GpuShareAdapter,
    _NoRedirect,
    _http_json,
    _validate_page,
)
from cloudgpu.errors import AdapterError, AuthFailedError, AuthRequiredError

FIXTURES = Path(__file__).parent / "fixtures"


def machine(
    machine_id,
    free=1,
    *,
    gpu_num=4,
    status=1,
    online=True,
    sku_status=1,
    sku_enable=1,
    price=2.5,
    gpu="4090-48G",
    memory="48GB",
    memory_total="257698037760",
    cuda="12.4",
    vm="docker",
):
    return {
        "machineId": machine_id,
        "regionName": "北京A区",
        "gpuNum": gpu_num,
        "gpuUsed": gpu_num - free,
        "status": status,
        "isOnline": online,
        "skuList": [
            {
                "skuName": "payg",
                "status": sku_status,
                "enable": sku_enable,
                "price": price,
            }
        ],
        "baseInfo": {
            "gpuName": gpu,
            "gpuMemory": memory,
            "memoryTotal": memory_total,
            "gpuToolkitVersion": cuda,
            "vmType": vm,
        },
    }


def page(items, total=None):
    return {
        "status": 0,
        "data": {
            "total": len(items) if total is None else total,
            "list": items,
        },
    }


def make_adapter(pages, token="cookie-token", token_file=None):
    calls = []

    def fetch(method, url, headers, payload, timeout):
        calls.append((method, url, headers, payload, timeout))
        page_number = int(parse_qs(urlparse(url).query)["pn"][0])
        response = pages[page_number]
        if isinstance(response, Exception):
            raise response
        return response

    adapter = GpuShareAdapter(
        token=token,
        token_file=token_file,
        fetch=fetch,
        env={},
    )
    return adapter, calls


class TokenTests(unittest.TestCase):
    def test_token_precedence_and_bearer_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpushare.token"
            path.write_text("file-token\n", encoding="utf-8")

            explicit = GpuShareAdapter(
                token="cookie",
                env={"CLOUDGPU_GPUSHARE_TOKEN": "env"},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(explicit._resolve_token(), "cookie")
            self.assertEqual(explicit._auth_value(), "Bearer cookie")

            from_env = GpuShareAdapter(
                token=None,
                env={"CLOUDGPU_GPUSHARE_TOKEN": "env"},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(from_env._resolve_token(), "env")
            self.assertEqual(from_env._auth_value(), "Bearer env")

            from_file = GpuShareAdapter(
                token=None,
                env={},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(from_file._resolve_token(), "file-token")

            bearer = GpuShareAdapter(
                token="Bearer abc",
                env={},
                fetch=lambda *a: {},
            )
            self.assertEqual(bearer._auth_value(), "Bearer abc")

    def test_expired_jwt_raises_with_cookie_hint(self):
        payload = base64.urlsafe_b64encode(
            json.dumps({"exp": 1}).encode()
        ).decode().rstrip("=")
        token = f"h.{payload}.s"
        adapter = GpuShareAdapter(
            token=token,
            env={},
            fetch=lambda *a: {},
            clock=lambda: datetime(2026, 12, 4, tzinfo=timezone.utc),
        )
        with self.assertRaises(AuthRequiredError) as ctx:
            adapter.require_token()
        self.assertIn("gpu_share_token", str(ctx.exception))
        self.assertIn("过期", str(ctx.exception))

    def test_non_jwt_token_not_blocked(self):
        adapter = GpuShareAdapter(
            token="opaque", env={}, fetch=lambda *a: {}
        )
        self.assertEqual(adapter.require_token(), "opaque")

    def test_jwt_without_exp_not_blocked(self):
        payload = base64.urlsafe_b64encode(b"{}").decode().rstrip("=")
        token = f"h.{payload}.s"
        adapter = GpuShareAdapter(
            token=token, env={}, fetch=lambda *a: {}
        )
        self.assertEqual(adapter.require_token(), token)

    def test_missing_token_raises_with_cookie_instruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = GpuShareAdapter(
                token=None,
                env={},
                token_file=Path(tmp) / "absent.token",
                fetch=lambda *a: {},
            )
            with self.assertRaises(AuthRequiredError) as ctx:
                adapter.require_token()
            text = str(ctx.exception)
            self.assertIn("gpu_share_token", text)
            self.assertIn("absent.token", text)
            self.assertIn("CLOUDGPU_GPUSHARE_TOKEN", text)


class ResponseTests(unittest.TestCase):
    def test_authorize_status_raises_auth_failed(self):
        for status in (401, 403, 20013):
            with self.subTest(status=status):
                adapter, _ = make_adapter({1: {"status": status}})
                with self.assertRaises(AuthFailedError):
                    adapter.list_machines(min_free=0)

    def test_nonzero_status_raises_adapter_error(self):
        adapter, _ = make_adapter({1: {"status": 500, "msg": "bad"}})
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0)


class PaginationTests(unittest.TestCase):
    def test_pagination_merges_pages(self):
        pages = {
            1: page([machine("m-1", 1)], total=2),
            2: page([machine("m-2", 2)], total=2),
        }
        adapter, calls = make_adapter(pages)
        offers = adapter.list_machines(
            min_free=0, page_size=1, max_pages=2
        )
        self.assertEqual([o.machine_id for o in offers], ["m-1", "m-2"])
        page_numbers = [
            int(parse_qs(urlparse(call[1]).query)["pn"][0])
            for call in calls
        ]
        self.assertEqual(page_numbers, [1, 2])

    def test_total_change_raises(self):
        pages = {
            1: page([machine("m-1")], total=2),
            2: page([machine("m-2")], total=3),
        }
        adapter, _ = make_adapter(pages)
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0, page_size=1, max_pages=3)

    def test_duplicate_machine_id_raises(self):
        pages = {
            1: page([machine("m-1")], total=2),
            2: page([machine("m-1")], total=2),
        }
        adapter, _ = make_adapter(pages)
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0, page_size=1, max_pages=2)

    def test_count_mismatch_raises(self):
        adapter, _ = make_adapter({1: page([machine("m-1")], total=3)})
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0, page_size=50)

    def test_max_pages_raises(self):
        adapter, _ = make_adapter(
            {1: page([machine("m-1")], total=100)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(
                min_free=0, page_size=10, max_pages=1
            )


class TransportTests(unittest.TestCase):
    def make_opener(self, code):
        class FakeOpener:
            def open(self, request, timeout):
                raise urllib.error.HTTPError(
                    request.full_url, code, "error", {}, None
                )

        return FakeOpener()

    def test_http_401_and_403_map_auth_failed(self):
        for code in (401, 403):
            with self.subTest(code=code):
                with patch(
                    "cloudgpu.adapters.gpushare."
                    "urllib.request.build_opener",
                    return_value=self.make_opener(code),
                ):
                    with self.assertRaises(AuthFailedError):
                        _http_json(
                            "GET",
                            "https://api.gpushare.com/x",
                            {},
                            None,
                            1,
                        )

    def test_http_500_maps_adapter_error(self):
        with patch(
            "cloudgpu.adapters.gpushare.urllib.request.build_opener",
            return_value=self.make_opener(500),
        ):
            with self.assertRaises(AdapterError):
                _http_json(
                    "GET", "https://api.gpushare.com/x", {}, None, 1
                )

    def test_string_status_401_maps_auth_failed(self):
        with self.assertRaises(AuthFailedError):
            _validate_page({"status": "401"})

    def test_top_level_envelope_is_supported(self):
        adapter, _ = make_adapter(
            {1: {"status": 0, "total": 1, "list": [machine("m-1", 1)]}}
        )
        offers = adapter.list_machines(min_free=0)
        self.assertEqual([o.machine_id for o in offers], ["m-1"])

    def test_numeric_string_fields_are_normalized(self):
        item = machine("m-1", 1)
        item["status"] = "1"
        item["gpuNum"] = "4"
        item["gpuUsed"] = "1"
        item["skuList"][0]["status"] = "1"
        item["skuList"][0]["enable"] = "1"
        item["skuList"][0]["price"] = "2.5"
        adapter, _ = make_adapter({1: page([item])})
        offer = adapter.list_machines(min_free=0)[0]
        self.assertEqual(offer.free, 3)
        self.assertEqual(offer.price_per_hour, 2.5)

    def test_redirect_handler_refuses(self):
        handler = _NoRedirect()
        request = urllib.request.Request(
            "https://www.gpushare.com/store"
        )
        with self.assertRaises(AdapterError) as ctx:
            handler.redirect_request(
                request,
                None,
                302,
                "Found",
                {},
                "https://evil.example/steal",
            )
        self.assertNotIn("evil.example", str(ctx.exception))


class MachineTests(unittest.TestCase):
    def test_machine_fields_and_extra(self):
        fixture = json.loads(
            (FIXTURES / "gpushare_machines_page1.json").read_text(
                encoding="utf-8"
            )
        )
        adapter, _ = make_adapter({1: fixture})
        offers = adapter.list_machines(min_free=0)
        offer = next(o for o in offers if o.machine_id == "m-1")
        self.assertEqual(offer.free, 3)
        self.assertEqual(offer.total, 4)
        self.assertEqual(offer.price_per_hour, 2.5)
        self.assertEqual(offer.region, "北京A区")
        self.assertEqual(offer.gpu_memory_gb, 48)
        self.assertAlmostEqual(offer.extra["ram_per_gpu_gb"], 60.0)
        self.assertEqual(offer.extra["gpu_toolkit_version"], "12.4")
        self.assertEqual(offer.extra["vm_type"], "docker")
        self.assertEqual(offer.extra["status"], 1)
        self.assertIs(offer.extra["is_online"], True)
        self.assertEqual(offer.extra["system"], "docker")
        self.assertIn("hire/create", offer.url)
        self.assertIn("m-1", offer.url)

    def test_ineligible_machines_are_skipped(self):
        no_payg = machine("m-5")
        no_payg["skuList"] = []
        items = [
            machine("m-1", 1),
            machine("m-2", 1, status=2),
            machine("m-3", 1, online=False),
            machine("m-4", 1, sku_status=0),
            no_payg,
        ]
        adapter, _ = make_adapter({1: page(items)})
        offers = adapter.list_machines(min_free=0)
        self.assertEqual([o.machine_id for o in offers], ["m-1"])

    def test_dirty_machine_raises(self):
        cases = []
        missing_id = machine("m-1")
        del missing_id["machineId"]
        cases.append(missing_id)
        bad_num = machine("m-2")
        bad_num["gpuNum"] = "abc"
        cases.append(bad_num)
        bad_status = machine("m-3")
        bad_status["status"] = "abc"
        cases.append(bad_status)

        for item in cases:
            with self.subTest(item=item.get("machineId")):
                adapter, _ = make_adapter({1: page([item])})
                with self.assertRaises(AdapterError):
                    adapter.list_machines(min_free=0)


class FilterTests(unittest.TestCase):
    def test_filter_gpu_model_substring(self):
        items = [
            machine("m-1", 1, gpu="4090-48G"),
            machine("m-2", 1, gpu="4090-24G"),
            machine("m-3", 1, gpu="A100-80G"),
        ]
        adapter, _ = make_adapter({1: page(items)})
        offers = adapter.list_machines(gpu_model="4090", min_free=0)
        self.assertEqual(
            [offer.machine_id for offer in offers], ["m-1", "m-2"]
        )

    def test_filter_region_substring(self):
        a = machine("m-1", 1)
        a["regionName"] = "北京A区"
        b = machine("m-2", 1)
        b["regionName"] = "北京B区"
        adapter, _ = make_adapter({1: page([a, b])})
        offers = adapter.list_machines(region="北京", min_free=0)
        self.assertEqual(len(offers), 2)
        offers = adapter.list_machines(region="B", min_free=0)
        self.assertEqual([offer.machine_id for offer in offers], ["m-2"])

    def test_filter_min_free(self):
        items = [machine("m-1", 3), machine("m-2", 0)]
        adapter, _ = make_adapter({1: page(items)})
        offers = adapter.list_machines(min_free=3)
        self.assertEqual([offer.machine_id for offer in offers], ["m-1"])

    def test_filter_max_price_excludes_missing_price(self):
        a = machine("m-1", 1, price=2.5)
        b = machine("m-2", 1)
        b["skuList"][0]["price"] = None
        adapter, _ = make_adapter({1: page([a, b])})
        offers = adapter.list_machines(min_free=0, max_price=3)
        self.assertEqual([offer.machine_id for offer in offers], ["m-1"])

    def test_filter_min_vram(self):
        items = [
            machine("m-1", 1, memory="48GB"),
            machine("m-2", 1, memory="24GB"),
        ]
        adapter, _ = make_adapter({1: page(items)})
        offers = adapter.list_machines(min_free=0, min_vram_gb=40)
        self.assertEqual([offer.machine_id for offer in offers], ["m-1"])

    def test_filter_min_ram_per_gpu(self):
        a = machine("m-1", 1, gpu_num=4, memory_total="257698037760")
        b = machine(
            "m-2",
            1,
            gpu_num=2,
            memory_total="68719476736",
        )
        adapter, _ = make_adapter({1: page([a, b])})
        offers = adapter.list_machines(min_free=0, min_ram_gb=40)
        self.assertEqual([offer.machine_id for offer in offers], ["m-1"])

    def test_filter_min_cuda_version(self):
        items = [
            machine("m-1", 1, cuda="12.10"),
            machine("m-2", 1, cuda="12.3"),
        ]
        adapter, _ = make_adapter({1: page(items)})
        offers = adapter.list_machines(min_free=0, min_cuda="12.4")
        self.assertEqual([offer.machine_id for offer in offers], ["m-1"])


class CatalogTests(unittest.TestCase):
    def test_models_and_regions_derive_counts(self):
        a = machine("m-1", 1, gpu="4090-48G", price=2.5)
        b = machine("m-2", 1, gpu="4090-48G", price=3.0)
        c = machine("m-3", 1, gpu="A100-80G", price=4.0)
        c["regionName"] = "北京B区"
        adapter, _ = make_adapter({1: page([a, b, c])})

        models = adapter.list_models()
        self.assertEqual(
            models,
            [
                {"name": "4090-48G", "count": 2, "min_price": 2.5},
                {"name": "A100-80G", "count": 1, "min_price": 4.0},
            ],
        )
        regions = adapter.list_regions()
        self.assertEqual(
            regions,
            [
                {"name": "北京A区", "count": 2},
                {"name": "北京B区", "count": 1},
            ],
        )


class PricePlanTests(unittest.TestCase):
    def test_prepaid_skus(self):
        item = machine("m-1", price=2.5)
        item["skuList"].extend(
            [
                {"skuName": "daily", "status": 1, "enable": 1, "price": 42.75},
                {"skuName": "weekly", "status": 1, "enable": 1, "price": 286.9},
                {"skuName": "monthly", "status": 1, "enable": 1, "price": 1100.1},
            ]
        )
        adapter, _ = make_adapter({1: page([item])})
        offer = adapter.list_machines(min_free=0)[0]
        plans = {
            plan["unit"]: plan["price"]
            for plan in offer.extra["price_plans"]
        }
        self.assertEqual(plans["hour"], 2.5)
        self.assertEqual(plans["day"], 42.75)
        self.assertEqual(plans["week"], 286.9)
        self.assertEqual(plans["month"], 1100.1)


class HardwareDetailTests(unittest.TestCase):
    def test_parses_hardware_and_network_fields(self):
        item = machine("m-1")
        item["baseInfo"].update({
            "cpuName": "Intel Xeon E5",
            "cpuCoreNum": 72,
            "physicalCpuNum": 36,
            "diskSize": str(500 * 1024**3),
            "diskType": "nvme",
            "gpuDriverVersion": "550.163.01",
            "osName": "ubuntu 22.04",
            "netUploadSpeed": str(25_000_000),
            "netDownloadSpeed": str(75_000_000),
            "minCudaVersion": "8.0",
        })
        item["rentEndTime"] = "2027-12-21T11:44:00.000Z"
        adapter, _ = make_adapter({1: page([item])})
        offer = adapter.list_machines(min_free=0)[0]
        self.assertEqual(offer.extra["cpu_cores"], 72)
        self.assertEqual(offer.extra["physical_cpu_num"], 36)
        self.assertEqual(offer.extra["disk_gb"], 500.0)
        self.assertEqual(offer.extra["disk_type"], "nvme")
        self.assertEqual(offer.extra["driver_version"], "550.163.01")
        self.assertEqual(offer.extra["os_name"], "ubuntu 22.04")
        self.assertEqual(offer.extra["net_upload_mbps"], 200.0)
        self.assertEqual(offer.extra["net_download_mbps"], 600.0)
        self.assertEqual(offer.extra["min_cuda_version"], "8.0")
        self.assertEqual(offer.extra["cpu_per_gpu"], 18.0)
        self.assertEqual(
            offer.extra["rent_deadline"],
            "2027-12-21T11:44:00.000Z",
        )
