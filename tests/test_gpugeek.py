import copy
import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from cloudgpu.adapters.gpugeek import GPUGeekAdapter
from cloudgpu.errors import AdapterError

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def page(items, *, total=None, pn=1, ps=100, discount="0.9"):
    data = {
        "total": len(items) if total is None else total,
        "pn": pn,
        "ps": ps,
        "list": items,
    }
    if discount is not None:
        data["instanceDiscount"] = discount
    return {"code": 0, "message": "success", "data": data}


def make_adapter(pages):
    calls = []

    def fetch(method, url, headers, body, timeout):
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        page_no = int(query.get("pn", ["1"])[0])
        calls.append(
            (parsed.path, page_no, int(query.get("ps", ["100"])[0]))
        )
        return pages[page_no]

    adapter = GPUGeekAdapter(
        fetch=fetch,
        clock=lambda: datetime(2026, 12, 4, tzinfo=timezone.utc),
    )
    return adapter, calls


class CloudParseTests(unittest.TestCase):
    def test_parses_cloud_offer(self):
        adapter, _ = make_adapter(
            {1: load("gpugeek_market_page1.json")}
        )
        offers = adapter.list_offers(min_free=0)
        self.assertEqual(len(offers), 2)
        a100 = next(o for o in offers if o.gpu_model == "A100-SXM4-80G")
        self.assertEqual(a100.platform, "gpugeek")
        self.assertEqual(a100.service_kind, "cloud")
        self.assertEqual(a100.free, 0)
        self.assertEqual(a100.total, 8)
        self.assertEqual(a100.region, "西北一区")
        self.assertEqual(a100.gpu_memory_gb, 80)
        self.assertAlmostEqual(a100.price_per_hour, 6.01)
        self.assertEqual(a100.charge_type, "payg")
        self.assertEqual(
            a100.machine_id,
            "qingyang-a|A100-SXM4-80G|AMD EPYC 7763 64-Core Processor|31c|127g|80g",
        )
        self.assertEqual(a100.checked_at, "2026-12-04T00:00:00Z")

    def test_member_discount_and_original_price(self):
        adapter, _ = make_adapter(
            {1: load("gpugeek_market_page1.json")}
        )
        a100 = next(
            o
            for o in adapter.list_offers(min_free=0)
            if o.gpu_model == "A100-SXM4-80G"
        )
        self.assertEqual(a100.extra["original_price"], 6.68)
        self.assertAlmostEqual(a100.price_per_hour, 6.01)
        self.assertEqual(a100.extra["instance_discount"], 0.9)

    def test_missing_or_zero_discount_means_one(self):
        for discount in (None, "0", 0):
            with self.subTest(discount=discount):
                items = load("gpugeek_market_page1.json")["data"]["list"]
                adapter, _ = make_adapter(
                    {1: page(items, discount=discount)}
                )
                a100 = next(
                    o
                    for o in adapter.list_offers(min_free=0)
                    if o.gpu_model == "A100-SXM4-80G"
                )
                self.assertAlmostEqual(a100.price_per_hour, 6.68)

    def test_extra_fields(self):
        adapter, _ = make_adapter(
            {1: load("gpugeek_market_page1.json")}
        )
        a100 = next(
            o
            for o in adapter.list_offers(min_free=0)
            if o.gpu_model == "A100-SXM4-80G"
        )
        extra = a100.extra
        self.assertEqual(extra["dc_id"], "qingyang-a")
        self.assertEqual(extra["region_name"], "西北地区")
        self.assertEqual(extra["cpu_name"], "AMD EPYC 7763 64-Core Processor")
        self.assertEqual(extra["cpu_core_num"], 31)
        self.assertEqual(extra["memory_bytes"], 136365211648)
        self.assertEqual(extra["memory_gb"], 127.0)
        self.assertEqual(extra["vram_gb"], 80.0)
        self.assertEqual(extra["label_id"], 0)
        self.assertEqual(extra["created_at"], "2026-01-20 15:41:58")
        self.assertEqual(extra["raw"]["gpuName"], "A100-SXM4-80G")

    def test_region_fallback(self):
        items = copy.deepcopy(
            load("gpugeek_market_page1.json")["data"]["list"]
        )
        del items[0]["dcName"]
        adapter, _ = make_adapter({1: page(items)})
        a100 = next(
            o
            for o in adapter.list_offers(min_free=0)
            if o.gpu_model == "A100-SXM4-80G"
        )
        self.assertEqual(a100.region, "西北地区")

        del items[0]["regionName"]
        adapter, _ = make_adapter({1: page(items)})
        a100 = next(
            o
            for o in adapter.list_offers(min_free=0)
            if o.gpu_model == "A100-SXM4-80G"
        )
        self.assertEqual(a100.region, "qingyang-a")

    def test_bad_discount_and_code(self):
        items = load("gpugeek_market_page1.json")["data"]["list"]
        adapter, _ = make_adapter({1: page(items, discount="-0.1")})
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)

        bad = {"code": 1, "message": "boom", "data": {"list": []}}
        adapter, _ = make_adapter({1: bad})
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)


class CloudPaginationTests(unittest.TestCase):
    def test_pagination_merges_pages(self):
        items = load("gpugeek_market_page1.json")["data"]["list"]
        pages = {
            1: page([items[0]], total=2, pn=1, ps=1),
            2: page([items[1]], total=2, pn=2, ps=1),
        }
        adapter, calls = make_adapter(pages)
        offers = adapter.list_offers(min_free=0, page_size=1)
        self.assertEqual(len(offers), 2)
        self.assertEqual([c[1] for c in calls], [1, 2])

    def test_total_changes_raises(self):
        items = load("gpugeek_market_page1.json")["data"]["list"]
        pages = {
            1: page([items[0]], total=2, pn=1, ps=1),
            2: page([items[1]], total=3, pn=2, ps=1),
        }
        adapter, _ = make_adapter(pages)
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0, page_size=1)

    def test_discount_changes_raises(self):
        items = load("gpugeek_market_page1.json")["data"]["list"]
        pages = {
            1: page([items[0]], total=2, pn=1, ps=1, discount="0.9"),
            2: page([items[1]], total=2, pn=2, ps=1, discount="0.8"),
        }
        adapter, _ = make_adapter(pages)
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0, page_size=1)

    def test_incomplete_and_duplicate_raise(self):
        items = load("gpugeek_market_page1.json")["data"]["list"]
        adapter, _ = make_adapter(
            {
                1: page([items[0]], total=2, pn=1, ps=100),
                2: page([], total=2, pn=2, ps=100),
            }
        )
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)

        adapter, _ = make_adapter(
            {1: page([items[0], items[0]], total=2)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)

    def test_max_pages_and_pn_ps_mismatch_raise(self):
        items = load("gpugeek_market_page1.json")["data"]["list"]
        adapter, _ = make_adapter(
            {1: page([items[0]], total=2, pn=1, ps=1)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0, page_size=1, max_pages=1)

        adapter, _ = make_adapter(
            {1: page([items[0], items[1]], pn=2, ps=100)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)

        adapter, _ = make_adapter(
            {1: page([items[0], items[1]], pn=1, ps=10)}
        )
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)

    def test_total_zero_with_items_raises(self):
        items = load("gpugeek_market_page1.json")["data"]["list"]
        adapter, _ = make_adapter({1: page([items[0]], total=0)})
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)


class CloudFilterTests(unittest.TestCase):
    def setUp(self):
        self.adapter, _ = make_adapter(
            {1: load("gpugeek_market_page1.json")}
        )

    def test_min_free_default(self):
        offers = self.adapter.list_offers()
        self.assertEqual([o.gpu_model for o in offers], ["RTX-4090-24G"])
        self.assertEqual(len(self.adapter.list_offers(min_free=0)), 2)

    def test_gpu_and_region_substring(self):
        self.assertEqual(
            [o.gpu_model for o in self.adapter.list_offers(gpu_model="4090")],
            ["RTX-4090-24G"],
        )
        self.assertEqual(
            [
                o.gpu_model
                for o in self.adapter.list_offers(
                    region="qingyang", min_free=0
                )
            ],
            ["A100-SXM4-80G"],
        )
        self.assertEqual(
            [
                o.gpu_model
                for o in self.adapter.list_offers(
                    region="西北", min_free=0
                )
            ],
            ["A100-SXM4-80G"],
        )

    def test_price_vram_ram_filters(self):
        offers = self.adapter.list_offers(max_price=5, min_free=0)
        self.assertEqual([o.gpu_model for o in offers], ["RTX-4090-24G"])
        offers = self.adapter.list_offers(min_vram_gb=40, min_free=0)
        self.assertEqual([o.gpu_model for o in offers], ["A100-SXM4-80G"])
        offers = self.adapter.list_offers(min_ram_gb=100, min_free=0)
        self.assertEqual([o.gpu_model for o in offers], ["RTX-4090-24G"])

    def test_sorted_by_price(self):
        offers = self.adapter.list_offers(min_free=0)
        self.assertAlmostEqual(offers[0].price_per_hour or 0, 4.5)
        self.assertAlmostEqual(offers[1].price_per_hour or 0, 6.01)

    def test_min_ram_excludes_zero_gpu_count(self):
        items = copy.deepcopy(
            load("gpugeek_market_page1.json")["data"]["list"]
        )
        items[1]["gpuNum"] = 0
        items[1]["gpuUsedNum"] = 0
        adapter, _ = make_adapter({1: page(items)})
        self.assertEqual(
            [
                o.gpu_model
                for o in adapter.list_offers(min_ram_gb=1, min_free=0)
            ],
            ["A100-SXM4-80G"],
        )

    def test_missing_price_sorts_last_and_excluded_by_max_price(self):
        items = copy.deepcopy(
            load("gpugeek_market_page1.json")["data"]["list"]
        )
        items[0]["price"] = ""
        adapter, _ = make_adapter({1: page(items)})
        offers = adapter.list_offers(min_free=0)
        self.assertIsNone(offers[-1].price_per_hour)
        self.assertEqual(offers[-1].gpu_model, "A100-SXM4-80G")
        self.assertEqual(
            [
                o.gpu_model
                for o in adapter.list_offers(
                    max_price=100, min_free=0
                )
            ],
            ["RTX-4090-24G"],
        )


class CloudDirtyDataTests(unittest.TestCase):
    def assert_bad(self, mutate):
        items = copy.deepcopy(
            load("gpugeek_market_page1.json")["data"]["list"]
        )
        mutate(items)
        adapter, _ = make_adapter({1: page(items)})
        with self.assertRaises(AdapterError):
            adapter.list_offers(min_free=0)

    def test_missing_required_fields(self):
        self.assert_bad(lambda items: items[0].pop("gpuName"))
        self.assert_bad(lambda items: items[0].pop("dcId"))

    def test_bad_quantities_and_prices(self):
        self.assert_bad(lambda items: items[0].update({"gpuUsedNum": 9}))
        self.assert_bad(lambda items: items[0].update({"gpuNum": -1}))
        self.assert_bad(lambda items: items[0].update({"price": "-1"}))
        self.assert_bad(lambda items: items[0].update({"vRam": "-1"}))


class BmsTests(unittest.TestCase):
    def make(self):
        return make_adapter({1: load("gpugeek_bms_page1.json")})

    def test_parses_all_specs(self):
        adapter, _ = self.make()
        rows = adapter.list_bms(min_available=0)
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            set(rows[0]),
            {
                "gpu_name", "gpu_num", "available", "price_per_month",
                "cpu_name", "cpu_cores", "memory_gb", "vram_gb",
                "disk", "nic", "region", "dc_id", "channel",
                "label_name", "raw",
            },
        )
        a800 = next(r for r in rows if r["gpu_name"] == "A800-SXM4-80GB")
        self.assertEqual(a800["gpu_num"], 8)
        self.assertEqual(a800["available"], 1)
        self.assertEqual(a800["price_per_month"], 26000.0)
        self.assertEqual(a800["cpu_cores"], 64)
        self.assertEqual(a800["memory_gb"], 2048.0)
        self.assertEqual(a800["vram_gb"], 80.0)
        self.assertEqual(a800["region"], "西北一区")
        self.assertEqual(a800["dc_id"], "qingyang-a")
        self.assertEqual(a800["channel"], "gic")
        self.assertEqual(a800["raw"]["gpuName"], "A800-SXM4-80GB")

    def test_same_model_specs_not_merged(self):
        adapter, _ = self.make()
        rows = [
            r
            for r in adapter.list_bms(min_available=0)
            if r["gpu_name"] == "RTX-4090-24G"
        ]
        self.assertEqual(
            sorted(r["price_per_month"] for r in rows),
            [8050.0, 8250.0, 18667.0],
        )
        self.assertIn("3840G  *4", rows[1]["disk"])

    def test_filters(self):
        adapter, _ = self.make()
        rows = adapter.list_bms()
        self.assertEqual(
            sorted(r["gpu_name"] for r in rows),
            ["A800-SXM4-80GB", "RTX-4090-24G"],
        )
        self.assertEqual(
            len(adapter.list_bms(gpu_model="4090", min_available=0)), 3
        )
        self.assertEqual(
            len(adapter.list_bms(region="北美", min_available=0)), 1
        )
        self.assertEqual(
            [
                r["price_per_month"]
                for r in adapter.list_bms(
                    max_price=9000, min_available=0
                )
            ],
            [8050.0, 8250.0],
        )
        self.assertEqual(
            [r["gpu_name"] for r in adapter.list_bms(
                min_vram_gb=48, min_available=0
            )],
            ["A800-SXM4-80GB"],
        )
        self.assertEqual(
            [r["gpu_name"] for r in adapter.list_bms(
                min_ram_gb=200, min_available=0
            )],
            ["A800-SXM4-80GB"],
        )

    def test_pagination_and_incomplete(self):
        items = load("gpugeek_bms_page1.json")["data"]["list"]
        pages = {
            1: page(items[:2], total=4, pn=1, ps=2),
            2: page(items[2:], total=4, pn=2, ps=2),
        }
        adapter, calls = make_adapter(pages)
        rows = adapter.list_bms(min_available=0, page_size=2)
        self.assertEqual(len(rows), 4)
        self.assertEqual([c[1] for c in calls], [1, 2])

        adapter, _ = make_adapter(
            {
                1: page(items[:2], total=4, pn=1, ps=2),
                2: page([], total=4, pn=2, ps=2),
            }
        )
        with self.assertRaises(AdapterError):
            adapter.list_bms(min_available=0, page_size=2)

    def test_repeated_page_raises(self):
        items = load("gpugeek_bms_page1.json")["data"]["list"]
        adapter, _ = make_adapter(
            {
                1: page(items[:2], total=4, pn=1, ps=2),
                2: page(items[:2], total=4, pn=2, ps=2),
            }
        )
        with self.assertRaises(AdapterError):
            adapter.list_bms(min_available=0, page_size=2)

    def test_total_changes_raises(self):
        items = load("gpugeek_bms_page1.json")["data"]["list"]
        adapter, _ = make_adapter(
            {
                1: page(items[:2], total=4, pn=1, ps=2),
                2: page(items[2:], total=5, pn=2, ps=2),
            }
        )
        with self.assertRaises(AdapterError):
            adapter.list_bms(min_available=0, page_size=2)

    def test_dirty_data(self):
        def assert_bad(mutate):
            items = copy.deepcopy(
                load("gpugeek_bms_page1.json")["data"]["list"]
            )
            mutate(items)
            adapter, _ = make_adapter({1: page(items)})
            with self.assertRaises(AdapterError):
                adapter.list_bms(min_available=0)

        assert_bad(lambda items: items[0].pop("gpuName"))
        assert_bad(lambda items: items[0].update({"count": -1}))
        assert_bad(lambda items: items[0].update({"price": "-1"}))
        assert_bad(lambda items: items[0].pop("count"))
        assert_bad(
            lambda items: items[0].update(
                {"dcName": "", "regionName": "", "dcId": ""}
            )
        )

    def test_zero_available_excluded_and_empty(self):
        items = load("gpugeek_bms_page1.json")["data"]["list"]
        adapter, _ = make_adapter({1: page(items)})
        self.assertEqual(
            len(adapter.list_bms()), 2
        )
        adapter, _ = make_adapter(
            {1: page([], total=0)}
        )
        self.assertEqual(adapter.list_bms(min_available=0), [])


class CatalogTests(unittest.TestCase):
    def make(self):
        market = load("gpugeek_market_page1.json")
        bms = load("gpugeek_bms_page1.json")

        def fetch(method, url, headers, body, timeout):
            path = urlparse(url).path
            if path == "/api/v1/compute/market/bms/tags":
                return load("gpugeek_bms_tags.json")
            if path == "/api/v1/compute/market/tags":
                return load("gpugeek_market_tags.json")
            if path == "/api/v1/compute/market/bms":
                return bms
            return market

        return GPUGeekAdapter(
            fetch=fetch,
            clock=lambda: datetime(2026, 12, 4, tzinfo=timezone.utc),
        )

    def test_cloud_models_include_zero_inventory_catalog(self):
        models = self.make().list_models()
        by_name = {m["name"]: m for m in models}
        self.assertEqual(by_name["A100-SXM4-80G"]["count"], 1)
        self.assertAlmostEqual(
            by_name["A100-SXM4-80G"]["min_price"], 6.01
        )
        self.assertEqual(by_name["RTX-4090-24G"]["count"], 1)
        self.assertAlmostEqual(
            by_name["RTX-4090-24G"]["min_price"], 4.5
        )
        self.assertEqual(by_name["H100-SXM5-80G"]["count"], 0)
        self.assertIsNone(by_name["H100-SXM5-80G"]["min_price"])

    def test_cloud_regions_include_zero_inventory_catalog(self):
        regions = {
            r["name"]: r["count"]
            for r in self.make().list_regions()
        }
        self.assertEqual(regions["西北一区"], 1)
        self.assertEqual(regions["北京一区"], 1)
        self.assertEqual(regions["上海一区"], 0)

    def test_bms_models_and_regions(self):
        adapter = self.make()
        models = {m["name"]: m for m in adapter.list_models(kind="bms")}
        self.assertEqual(models["A800-SXM4-80GB"]["count"], 1)
        self.assertEqual(models["A800-SXM4-80GB"]["min_price"], 26000.0)
        self.assertEqual(models["RTX-4090-24G"]["count"], 3)
        self.assertEqual(models["RTX-4090-24G"]["min_price"], 8050.0)
        self.assertEqual(models["RTX-4090-48G"]["count"], 0)
        regions = {
            r["name"]: r["count"]
            for r in adapter.list_regions(kind="bms")
        }
        self.assertEqual(regions["西北一区"], 3)
        self.assertEqual(regions["北美一区"], 1)
        self.assertEqual(regions["国产专区"], 0)

    def test_invalid_kind_raises(self):
        adapter = self.make()
        with self.assertRaises(ValueError):
            adapter.list_models(kind="gpu")
        with self.assertRaises(ValueError):
            adapter.list_regions(kind="gpu")

    def test_bad_tags_raise(self):
        market = load("gpugeek_market_page1.json")
        bms = load("gpugeek_bms_page1.json")

        def fetch(method, url, headers, body, timeout):
            path = urlparse(url).path
            if path in (
                "/api/v1/compute/market/tags",
                "/api/v1/compute/market/bms/tags",
            ):
                return {"code": 1, "message": "boom", "data": {}}
            if path == "/api/v1/compute/market/bms":
                return bms
            return market

        adapter = GPUGeekAdapter(fetch=fetch)
        with self.assertRaises(AdapterError):
            adapter.list_models()
        with self.assertRaises(AdapterError):
            adapter.list_regions(kind="bms")





class BMSOfferTests(unittest.TestCase):
    def adapter(self, items):
        return make_adapter({1: page(items)})[0]

    def test_maps_monthly_price_and_plan(self):
        adapter = self.adapter(load("gpugeek_bms_page1.json")["data"]["list"])
        offers = adapter.list_bms_offers(min_available=0)
        self.assertEqual(len(offers), 4)
        offer = next(o for o in offers if "A800" in o.gpu_model)
        self.assertEqual(offer.platform, "gpugeek")
        self.assertEqual(offer.service_kind, "bms")
        self.assertEqual(offer.free, 1)
        self.assertIsNone(offer.total)
        self.assertIsNone(offer.price_per_hour)
        self.assertEqual(offer.charge_type, "monthly")
        self.assertEqual(offer.extra["price_per_month"], 26000.0)
        self.assertEqual(offer.extra["gpu_num"], 8)
        self.assertEqual(
            offer.extra["price_plans"],
            [{
                "unit": "month",
                "price": 26000.0,
                "original": 26000.0,
                "member": None,
                "scope": "machine",
                "raw": {},
            }],
        )
        self.assertTrue(offer.machine_id.startswith("bms:qingyang-a:"))
        target = urlparse(offer.url)
        self.assertEqual(target.path, "/gpuBms/create-bms")
        params = parse_qs(target.query)
        self.assertEqual(params["gpuName"], [offer.gpu_model])
        self.assertEqual(params["dcId"], [offer.extra["dc_id"]])

    def test_missing_price_keeps_none_and_empty_plans(self):
        item = copy.deepcopy(load("gpugeek_bms_page1.json")["data"]["list"][0])
        item["price"] = None
        offer = self.adapter([item]).list_bms_offers(min_available=0)[0]
        self.assertIsNone(offer.extra["price_per_month"])
        self.assertEqual(offer.extra["price_plans"], [])

    def test_duplicate_bms_machine_raises(self):
        item = copy.deepcopy(load("gpugeek_bms_page1.json")["data"]["list"][0])
        with self.assertRaises(AdapterError):
            self.adapter([item, item]).list_bms_offers(min_available=0)

    def test_invalid_bms_row_raises(self):
        item = copy.deepcopy(load("gpugeek_bms_page1.json")["data"]["list"][0])
        del item["count"]
        with self.assertRaises(AdapterError):
            self.adapter([item]).list_bms_offers()
