import json
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.adapters.mornai import MornAIAdapter
from cloudgpu.errors import AdapterError

FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class MornAIAdapterTests(unittest.TestCase):
    def make(self, payload):
        calls = []

        def fetch(url, headers, timeout):
            calls.append((url, headers, timeout))
            if isinstance(payload, Exception):
                raise payload
            return payload

        adapter = MornAIAdapter(
            fetch=fetch,
            clock=lambda: datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc),
        )
        return adapter, calls

    def test_parses_cloud_fixture(self):
        fixture = load("mornai_cloud.json")
        adapter, calls = self.make(fixture)
        offers = adapter.list_offers(kind="cloud")
        self.assertEqual(len(offers), len(fixture["data"]))
        source = {item["name"]: item for item in fixture["data"]}
        by_model = {o.gpu_model: o for o in offers}
        self.assertEqual(
            by_model["RTX4090_48"].free, source["RTX4090_48"]["count"]
        )
        self.assertEqual(
            by_model["RTX4090_48"].gpu_memory_gb,
            source["RTX4090_48"]["gpuMemory"],
        )
        self.assertEqual(
            by_model["RTX4090_48"].display_name,
            source["RTX4090_48"]["shortName"],
        )
        self.assertEqual(by_model["RTX4090_48"].checked_at, "2026-12-03T12:00:00Z")
        self.assertIsNone(by_model["RTX4090_48"].extra)
        self.assertFalse(adapter.capabilities.machine_level)
        self.assertIn("/cloud/resource/gpu/count", calls[0][0])
        self.assertEqual(calls[0][1]["tenant-id"], "1")

    def test_maps_known_fields_exactly(self):
        payload = {
            "code": 0,
            "data": [
                {
                    "name": "X",
                    "shortName": "X 24G",
                    "description": "desc",
                    "gpuMemory": 24,
                    "count": 3,
                }
            ],
        }
        adapter, _ = self.make(payload)
        offer = adapter.list_offers(kind="cloud")[0]
        self.assertEqual(offer.gpu_model, "X")
        self.assertEqual(offer.display_name, "X 24G")
        self.assertEqual(offer.description, "desc")
        self.assertEqual(offer.gpu_memory_gb, 24)
        self.assertEqual(offer.free, 3)
        self.assertIsNone(offer.total)
        self.assertEqual(offer.url, MornAIAdapter.MARKET_URL)

    def test_parses_container_fixture(self):
        adapter, calls = self.make(load("mornai_container.json"))
        offers = adapter.list_offers(kind="container")
        self.assertEqual(len(offers), 11)
        self.assertEqual(offers[0].service_kind, "container")
        self.assertIn("/container/resource/gpu/count", calls[0][0])

    def test_none_kind_defaults_to_cloud(self):
        fixture = load("mornai_cloud.json")
        adapter, calls = self.make(fixture)
        offers = adapter.list_offers(kind=None)
        self.assertEqual(len(offers), len(fixture["data"]))
        self.assertTrue(all(o.service_kind == "cloud" for o in offers))
        self.assertIn("/cloud/resource/gpu/count", calls[0][0])

    def test_invalid_kind_raises_value_error(self):
        adapter, _ = self.make({})
        with self.assertRaises(ValueError):
            adapter.list_offers(kind="vm")

    def test_nonzero_code_raises_adapter_error(self):
        adapter, _ = self.make({"code": 500, "msg": "boom", "data": None})
        with self.assertRaises(AdapterError) as ctx:
            adapter.list_offers(kind="cloud")
        self.assertIn("500", str(ctx.exception))

    def test_data_not_list_raises(self):
        adapter, _ = self.make({"code": 0, "data": {}})
        with self.assertRaises(AdapterError):
            adapter.list_offers(kind="cloud")

    def test_missing_name_raises(self):
        adapter, _ = self.make({"code": 0, "data": [{"count": 1}]})
        with self.assertRaises(AdapterError):
            adapter.list_offers(kind="cloud")

    def test_non_integer_count_raises(self):
        for bad in (True, "1", 1.5, None):
            with self.subTest(bad=bad):
                adapter, _ = self.make(
                    {"code": 0, "data": [{"name": "X", "count": bad}]}
                )
                with self.assertRaises(AdapterError):
                    adapter.list_offers(kind="cloud")

    def test_negative_count_raises(self):
        adapter, _ = self.make({"code": 0, "data": [{"name": "X", "count": -1}]})
        with self.assertRaises(AdapterError):
            adapter.list_offers(kind="cloud")

    def test_unknown_fields_are_preserved_in_extra(self):
        payload = {
            "code": 0,
            "data": [
                {
                    "name": "X",
                    "count": 1,
                    "machineTag": "A区",
                    "hourlyPrice": 2.5,
                }
            ],
        }
        adapter, _ = self.make(payload)
        offer = adapter.list_offers(kind="cloud")[0]
        self.assertEqual(offer.extra, {"machineTag": "A区", "hourlyPrice": 2.5})

    def test_fetch_exception_is_wrapped(self):
        adapter, _ = self.make(OSError("connection reset"))
        with self.assertRaises(AdapterError):
            adapter.list_offers(kind="cloud")
