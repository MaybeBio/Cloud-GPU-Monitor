import copy
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from cloudgpu.adapters.matpool import MatpoolAdapter
from cloudgpu.errors import AdapterError

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads(
        (FIXTURES / name).read_text(encoding="utf-8")
    )


def machine(agent_id, *, domain=0, available=1, total=8):
    item = copy.deepcopy(load("matpool_machines_page1.json")["machines"][0])
    item["agentId"] = agent_id
    item["domain"] = domain
    item["gpu"]["available"] = available
    item["gpu"]["total"] = total
    return item


def page(machines, *, total=None, num_pages=1, page_no=1, per_page=100):
    return {
        "code": 0,
        "msg": "",
        "pagination": {
            "total": len(machines) if total is None else total,
            "numPages": num_pages,
            "page": page_no,
            "perPage": per_page,
        },
        "machines": machines,
    }


def make_adapter(pages):
    calls = []

    def fetch(method, url, headers, body, timeout):
        query = parse_qs(urlparse(url).query)
        page_no = int(query["page"][0])
        calls.append(page_no)
        return pages[page_no]

    adapter = MatpoolAdapter(
        fetch=fetch,
        clock=lambda: datetime(2026, 12, 4, tzinfo=timezone.utc),
    )
    return adapter, calls


class ParseTests(unittest.TestCase):
    def test_parses_fixture(self):
        adapter, _ = make_adapter(
            {1: load("matpool_machines_page1.json")}
        )
        offers = adapter.list_machines(min_free=0)
        self.assertEqual(len(offers), 2)
        a16 = next(o for o in offers if o.gpu_model == "NVIDIA A16")
        self.assertEqual(a16.region, "1区")
        self.assertEqual(a16.free, 7)
        self.assertEqual(a16.total, 32)
        self.assertEqual(a16.gpu_memory_gb, 15)
        self.assertAlmostEqual(a16.price_per_hour, 0.55)
        self.assertEqual(a16.machine_id, "117")
        a2000 = next(
            o for o in offers if o.gpu_model == "NVIDIA RTX A2000"
        )
        self.assertEqual(a2000.region, "16区")
        self.assertAlmostEqual(a2000.price_per_hour, 0.85)

    def test_extra_fields(self):
        adapter, _ = make_adapter(
            {1: load("matpool_machines_page1.json")}
        )
        offer = next(
            o for o in adapter.list_machines(min_free=0)
            if o.gpu_model == "NVIDIA A16"
        )
        extra = offer.extra
        self.assertEqual(extra["domain"], 0)
        self.assertEqual(extra["region_code"], 0)
        self.assertEqual(extra["cpu_cores"], 96)
        self.assertEqual(extra["ram_mb"], 14336)
        self.assertAlmostEqual(extra["ram_per_gpu_gb"], 14.0)
        self.assertEqual(extra["total_ram_mb"], 524288)
        self.assertEqual(extra["disk_gb"], 100)
        self.assertEqual(extra["pcie_ver"], "4")
        self.assertEqual(extra["driver"], "510.108.03")
        self.assertEqual(extra["max_cuda"], "")
        self.assertAlmostEqual(extra["tflops"], 2.19)
        self.assertIs(extra["is_proprietary"], False)

    def test_unknown_domain_fallback(self):
        item = machine(500, domain=99)
        adapter, _ = make_adapter({1: page([item])})
        offer = adapter.list_machines(min_free=0)[0]
        self.assertEqual(offer.region, "domain-99")
        self.assertEqual(offer.extra["domain"], 99)

    def test_zero_available_excluded_by_default(self):
        item = machine(600, available=0)
        adapter, _ = make_adapter({1: page([item])})
        self.assertEqual(adapter.list_machines(), [])
        self.assertEqual(len(adapter.list_machines(min_free=0)), 1)


class PaginationTests(unittest.TestCase):
    def test_pagination_merges_pages(self):
        adapter, calls = make_adapter(
            {
                1: page([machine(1)], total=2, num_pages=2, per_page=1),
                2: page([machine(2)], total=2, num_pages=2, page_no=2, per_page=1),
            }
        )
        offers = adapter.list_machines(
            min_free=0, page_size=1, max_pages=2
        )
        self.assertEqual(len(offers), 2)
        self.assertEqual(calls, [1, 2])

    def test_total_change_raises(self):
        adapter, _ = make_adapter(
            {
                1: page([machine(1)], total=2, num_pages=2, per_page=1),
                2: page([machine(2)], total=3, num_pages=2, page_no=2, per_page=1),
            }
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(
                min_free=0, page_size=1, max_pages=2
            )

    def test_duplicate_agent_id_raises(self):
        adapter, _ = make_adapter(
            {
                1: page([machine(1)], total=2, num_pages=2, per_page=1),
                2: page([machine(1)], total=2, num_pages=2, page_no=2, per_page=1),
            }
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(
                min_free=0, page_size=1, max_pages=2
            )

    def test_count_mismatch_raises(self):
        adapter, _ = make_adapter(
            {1: page([machine(1)], total=3, num_pages=1)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0)

    def test_max_pages_raises(self):
        adapter, _ = make_adapter(
            {1: page([machine(1)], total=100, num_pages=100)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(
                min_free=0, page_size=10, max_pages=1
            )


class ValidationTests(unittest.TestCase):
    def test_dirty_machine_raises(self):
        cases = []
        missing_id = machine(1)
        del missing_id["agentId"]
        cases.append(missing_id)
        bad_available = machine(2)
        bad_available["gpu"]["available"] = "abc"
        cases.append(bad_available)
        bad_price = machine(3)
        bad_price["hardware"]["priceMillicent"] = "abc"
        cases.append(bad_price)
        for item in cases:
            with self.subTest(item=item.get("agentId")):
                adapter, _ = make_adapter({1: page([item])})
                with self.assertRaises(AdapterError):
                    adapter.list_machines(min_free=0)

    def test_total_zero_with_machines_raises(self):
        adapter, _ = make_adapter(
            {1: page([machine(1)], total=0, num_pages=0)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0)

    def test_total_zero_empty_returns_empty(self):
        adapter, _ = make_adapter(
            {1: page([], total=0, num_pages=0)}
        )
        self.assertEqual(adapter.list_machines(min_free=0), [])

    def test_missing_domain_raises(self):
        item = machine(1)
        del item["domain"]
        adapter, _ = make_adapter({1: page([item])})
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0)

    def test_negative_price_raises(self):
        item = machine(1)
        item["hardware"]["priceMillicent"] = -50000
        item["hardware"]["discountPriceMillicent"] = None
        adapter, _ = make_adapter({1: page([item])})
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0)

    def test_missing_pagination_raises(self):
        payload = page([machine(1)])
        del payload["pagination"]
        adapter, _ = make_adapter({1: payload})
        with self.assertRaises(AdapterError):
            adapter.list_machines(min_free=0)


class FilterTests(unittest.TestCase):
    def test_filters(self):
        adapter, _ = make_adapter(
            {1: load("matpool_machines_page1.json")}
        )
        self.assertEqual(
            [o.gpu_model for o in adapter.list_machines(gpu_model="A2000")],
            ["NVIDIA RTX A2000"],
        )
        self.assertEqual(
            [o.gpu_model for o in adapter.list_machines(region="1区")],
            ["NVIDIA A16"],
        )
        self.assertEqual(
            [o.gpu_model for o in adapter.list_machines(min_free=2)],
            ["NVIDIA A16"],
        )
        self.assertEqual(
            [o.gpu_model for o in adapter.list_machines(max_price=0.8)],
            ["NVIDIA A16"],
        )
        self.assertEqual(
            [o.gpu_model for o in adapter.list_machines(min_vram_gb=13)],
            ["NVIDIA A16"],
        )
        self.assertEqual(
            [o.gpu_model for o in adapter.list_machines(min_ram_gb=20)],
            ["NVIDIA RTX A2000"],
        )

    def test_models_and_regions(self):
        adapter, _ = make_adapter(
            {1: load("matpool_machines_page1.json")}
        )
        models = adapter.list_models()
        self.assertEqual(
            [m["name"] for m in models],
            ["NVIDIA A16", "NVIDIA RTX A2000"],
        )
        self.assertAlmostEqual(models[0]["min_price"], 0.55)
        regions = {
            item["name"]: item["count"]
            for item in adapter.list_regions()
        }
        self.assertEqual(regions, {"1区": 1, "16区": 1})


class PricePlanTests(unittest.TestCase):
    def test_prepaid_items(self):
        item = machine(900)
        item["items"] = [
            {"paymentType": 5, "prices": [{"type": 1, "priceCent": 1188}]},
            {"paymentType": 3, "prices": [{"type": 1, "priceCent": 7392}]},
            {"paymentType": 1, "prices": [{"type": 1, "priceCent": 27720}]},
        ]
        adapter, _ = make_adapter({1: page([item])})
        offer = adapter.list_machines(min_free=0)[0]
        plans = {
            plan["unit"]: plan["price"]
            for plan in offer.extra["price_plans"]
        }
        self.assertEqual(plans["hour"], 0.55)
        self.assertEqual(plans["day"], 11.88)
        self.assertEqual(plans["week"], 73.92)
        self.assertEqual(plans["month"], 277.2)

    def test_hardware_items_fallback(self):
        item = machine(901)
        item["hardware"]["items"] = [
            {"paymentType": 5, "prices": [{"type": 1, "priceCent": 100}]},
        ]
        adapter, _ = make_adapter({1: page([item])})
        offer = adapter.list_machines(min_free=0)[0]
        plans = {
            plan["unit"]: plan["price"]
            for plan in offer.extra["price_plans"]
        }
        self.assertEqual(plans["day"], 1.0)
