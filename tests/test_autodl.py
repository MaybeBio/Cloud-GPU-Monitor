import base64
import copy
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.adapters.autodl import AutoDLAdapter, _machine_create_url
from cloudgpu.errors import (
    AdapterError,
    AuthFailedError,
    AuthRequiredError,
    OrderRejectedError,
    OrderUncertainError,
)

FIXTURES = Path(__file__).parent / "fixtures"


def make_adapter(responses, token="tok", clock=None, token_file=None):
    calls = []

    def fetch(method, url, headers, payload, timeout):
        calls.append((method, url, headers, payload, timeout))
        response = responses.pop(0) if isinstance(responses, list) else responses
        if isinstance(response, Exception):
            raise response
        return response

    adapter = AutoDLAdapter(
        token=token,
        token_file=token_file,
        fetch=fetch,
        clock=clock,
        env={},
    )
    return adapter, calls


class MetadataTests(unittest.TestCase):
    def test_declares_purchase_and_instances(self):
        caps = AutoDLAdapter(token="x").capabilities
        self.assertFalse(caps.read_only)
        self.assertTrue(caps.purchase)
        self.assertTrue(caps.instances)
        self.assertTrue(caps.stop)
        self.assertFalse(caps.ttl)

    def test_list_models_parses_fixture(self):
        fixture = json.loads(
            (FIXTURES / "autodl_gpu_type.json").read_text(encoding="utf-8")
        )
        adapter, calls = make_adapter(fixture)
        models = adapter.list_models()
        self.assertEqual(len(models), len(fixture["data"]))
        source = {item["gpu_name"]: item for item in fixture["data"]}
        sample = next(m for m in models if m.memory_gb is not None)
        self.assertEqual(
            sample.memory_gb,
            round(source[sample.name]["gpu_memory"] / 1024**3),
        )
        self.assertFalse(any("Authorization" in c[2] for c in calls))

    def test_memory_gb_conversion(self):
        payload = {
            "code": "Success",
            "data": [
                {
                    "gpu_name": "X",
                    "gpu_memory": 34359738368,
                    "gpu_series_type": "NVIDIA-Ada",
                    "chip_corp": "nvidia",
                    "cpu_arch": "x86",
                }
            ],
        }
        adapter, _ = make_adapter(payload)
        self.assertEqual(adapter.list_models()[0].memory_gb, 32)

    def test_list_regions_filters_hidden_and_groups(self):
        payload = {
            "code": "Success",
            "data": [
                {
                    "region_sign": "west-B",
                    "region_name": "西北B区",
                    "data_center": "westDC3",
                    "visible": "all",
                    "used_for": "all",
                },
                {
                    "region_sign": "west-C",
                    "region_name": "西北B区",
                    "data_center": "westDC3",
                    "visible": "all",
                    "used_for": "all",
                },
                {
                    "region_sign": "west-X",
                    "region_name": "企业区",
                    "data_center": "westDC2",
                    "visible": "enterprise",
                    "used_for": "all",
                },
            ],
        }
        adapter, _ = make_adapter(payload)
        regions = adapter.list_regions()
        self.assertEqual([r.region_sign for r in regions], ["west-B", "west-C"])
        groups = adapter.region_groups()
        self.assertEqual(groups[0].region_name, "西北B区")
        self.assertEqual(groups[0].region_signs, ("west-B", "west-C"))

    def test_public_methods_do_not_require_token(self):
        payload = {"code": "Success", "data": []}
        adapter = AutoDLAdapter(
            token=None,
            env={},
            fetch=lambda *a: payload,
        )
        self.assertEqual(adapter.list_models(), [])
        self.assertEqual(adapter.list_regions(), [])

    def test_models_null_data_raises(self):
        adapter, _ = make_adapter({"code": "Success", "data": None})
        with self.assertRaises(AdapterError):
            adapter.list_models()

    def test_regions_null_data_raises(self):
        adapter, _ = make_adapter({"code": "Success", "data": None})
        with self.assertRaises(AdapterError):
            adapter.list_regions()


class AuthTests(unittest.TestCase):
    def test_missing_token_raises_with_instructions(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = AutoDLAdapter(
                token=None,
                env={},
                token_file=Path(tmp) / "absent.token",
                fetch=lambda *a: {},
            )
            with self.assertRaises(AuthRequiredError) as ctx:
                adapter._require_token()
            text = str(ctx.exception)
            self.assertIn("CLOUDGPU_AUTODL_TOKEN", text)
            self.assertIn("absent.token", text)

    def test_offers_missing_token_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = AutoDLAdapter(
                token=None,
                env={},
                token_file=Path(tmp) / "absent.token",
                fetch=lambda *a: {"code": "Success", "data": []},
            )
            with self.assertRaises(AuthRequiredError):
                adapter.list_offers()

    def test_machines_missing_token_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = AutoDLAdapter(
                token=None,
                env={},
                token_file=Path(tmp) / "absent.token",
                fetch=lambda *a: {"code": "Success", "data": []},
            )
            with self.assertRaises(AuthRequiredError):
                adapter.list_machines(
                    region="西北B区", gpu_model="RTX 4090"
                )

    def test_require_token_public_method(self):
        adapter = AutoDLAdapter(token="tok", env={}, fetch=lambda *a: {})
        self.assertEqual(adapter.require_token(), "tok")

    def test_token_precedence_explicit_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "token"
            path.write_text("file-token\n", encoding="utf-8")
            explicit = AutoDLAdapter(
                token="explicit",
                env={"CLOUDGPU_AUTODL_TOKEN": "env"},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(explicit._resolve_token(), "explicit")
            from_env = AutoDLAdapter(
                token=None,
                env={"CLOUDGPU_AUTODL_TOKEN": "env"},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(from_env._resolve_token(), "env")
            from_file = AutoDLAdapter(
                token=None,
                env={},
                token_file=path,
                fetch=lambda *a: {},
            )
            self.assertEqual(from_file._resolve_token(), "file-token")

    def test_expired_token_raises(self):
        payload = base64.urlsafe_b64encode(
            json.dumps({"exp": 1}).encode()
        ).decode().rstrip("=")
        token = f"h.{payload}.s"
        adapter = AutoDLAdapter(
            token=token,
            env={},
            fetch=lambda *a: {},
            clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        with self.assertRaises(AuthRequiredError):
            adapter._require_token()

    def test_authorize_failed_raises_auth_failed(self):
        adapter, _ = make_adapter(
            {"code": "AuthorizeFailed", "msg": "登录态失效"}
        )
        with self.assertRaises(AuthFailedError):
            adapter.list_models()

    def test_non_success_code_raises_adapter_error(self):
        adapter, _ = make_adapter({"code": "BadRequest", "msg": "bad"})
        with self.assertRaises(AdapterError):
            adapter.list_models()

    def test_token_not_in_error_message(self):
        adapter, _ = make_adapter(
            {"code": "AuthorizeFailed", "msg": "登录态失效"},
            token="SECRET-TOKEN",
        )
        with self.assertRaises(AuthFailedError) as ctx:
            adapter.list_models()
        self.assertNotIn("SECRET-TOKEN", str(ctx.exception))


REGIONS = {
    "code": "Success",
    "data": [
        {
            "region_sign": "west-B",
            "region_name": "西北B区",
            "data_center": "westDC3",
            "visible": "all",
            "used_for": "all",
        },
        {
            "region_sign": "west-C",
            "region_name": "西北B区",
            "data_center": "westDC3",
            "visible": "all",
            "used_for": "all",
        },
        {
            "region_sign": "bj-B1",
            "region_name": "北京B区",
            "data_center": "beijingDC2",
            "visible": "all",
            "used_for": "all",
        },
    ],
}

CATALOG = {
    "code": "Success",
    "data": [
        {"gpu_name": "RTX 4090", "gpu_memory": 25769803776},
        {"gpu_name": "A100-SXM4-80GB", "gpu_memory": 85899345920},
        {"gpu_name": "RTX 5090", "gpu_memory": 34359738368},
    ],
}

COUNTS = {
    "west-B": {
        "code": "Success",
        "data": [
            {"RTX 4090": {"idle_gpu_num": 3, "total_gpu_num": 10}},
            {"A100-SXM4-80GB": {"idle_gpu_num": 0, "total_gpu_num": 2}},
        ],
    },
    "bj-B1": {
        "code": "Success",
        "data": [
            {"RTX 5090": {"idle_gpu_num": 1, "total_gpu_num": 4}},
        ],
    },
}


def make_region_dispatcher(counts, regions=None, catalog=None):
    calls = []

    def fetch(method, url, headers, payload, timeout):
        calls.append((method, url, payload))
        if url.endswith("/region/list"):
            return regions or REGIONS
        if url.endswith("/machine/gpu_type"):
            return catalog or CATALOG
        if url.endswith("/machine/region/gpu_type"):
            return counts[payload["region_sign_list"][0]]
        raise AssertionError(url)

    return fetch, calls


def make_machine_dispatcher(regions, catalog, pages):
    calls = []

    def fetch(method, url, headers, payload, timeout):
        calls.append((method, url, payload))
        if url.endswith("/region/list"):
            return regions
        if url.endswith("/machine/gpu_type"):
            return catalog
        if url.endswith("/user/machine/list"):
            return pages[payload["page_index"]]
        raise AssertionError(url)

    return fetch, calls


def host(machine_id, idle, *, price=2500, online=1, **extra):
    data = {
        "machine_id": machine_id,
        "gpu_name": "RTX 4090",
        "gpu_idle_num": idle,
        "gpu_number": 4,
        "payg_price": price,
        "on_line": online,
        "region_sign": "west-B",
        "region_name": "西北B区",
    }
    data.update(extra)
    return data


def fixed_clock():
    return datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


class RegionOfferTests(unittest.TestCase):
    def test_offers_parse_region_counts(self):
        fetch, _ = make_region_dispatcher(COUNTS)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offers = adapter.list_offers()
        self.assertEqual(len(offers), 3)
        by_key = {(o.region, o.gpu_model): o for o in offers}
        rtx = by_key[("西北B区", "RTX 4090")]
        self.assertEqual(rtx.free, 3)
        self.assertEqual(rtx.total, 10)
        self.assertEqual(rtx.gpu_memory_gb, 24)
        self.assertEqual(rtx.service_kind, "region")
        self.assertEqual(rtx.checked_at, "2026-12-03T12:00:00Z")
        self.assertEqual(rtx.extra["data_center"], "westDC3")
        self.assertEqual(by_key[("北京B区", "RTX 5090")].free, 1)

    def test_offers_filter_by_region(self):
        fetch, calls = make_region_dispatcher(COUNTS)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offers = adapter.list_offers(regions=["北京B区"])
        self.assertEqual([o.gpu_model for o in offers], ["RTX 5090"])
        counts_calls = [
            c for c in calls if c[1].endswith("/machine/region/gpu_type")
        ]
        self.assertEqual(len(counts_calls), 1)

    def test_offers_filter_by_model(self):
        fetch, _ = make_region_dispatcher(COUNTS)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offers = adapter.list_offers(models=("4090",))
        self.assertEqual([o.gpu_model for o in offers], ["RTX 4090"])

    def test_offers_duplicate_model_last_wins(self):
        regions = {
            "code": "Success",
            "data": [
                {
                    "region_sign": "west-B",
                    "region_name": "西北B区",
                    "data_center": "westDC3",
                    "visible": "all",
                    "used_for": "all",
                }
            ],
        }
        catalog = {
            "code": "Success",
            "data": [{"gpu_name": "X", "gpu_memory": 1073741824}],
        }
        counts = {
            "west-B": {
                "code": "Success",
                "data": [
                    {"X": {"idle_gpu_num": 1, "total_gpu_num": 5}},
                    {"X": {"idle_gpu_num": 4, "total_gpu_num": 5}},
                ],
            }
        }
        fetch, _ = make_region_dispatcher(counts, regions, catalog)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        self.assertEqual(adapter.list_offers()[0].free, 4)

    def test_offers_dirty_count_raises(self):
        regions = {
            "code": "Success",
            "data": [
                {
                    "region_sign": "west-B",
                    "region_name": "西北B区",
                    "data_center": "westDC3",
                    "visible": "all",
                    "used_for": "all",
                }
            ],
        }
        counts = {
            "west-B": {
                "code": "Success",
                "data": [
                    {
                        "RTX 4090": {
                            "idle_gpu_num": "3",
                            "total_gpu_num": 10,
                        }
                    }
                ],
            }
        }
        fetch, _ = make_region_dispatcher(counts, regions)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        with self.assertRaises(AdapterError):
            adapter.list_offers()

    def test_offers_empty_data_returns_empty(self):
        counts = {
            "west-B": {"code": "Success", "data": []},
            "bj-B1": {"code": "Success", "data": []},
        }
        fetch, _ = make_region_dispatcher(counts)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        self.assertEqual(adapter.list_offers(), [])

    def test_offers_region_filter_no_match_raises(self):
        fetch, _ = make_region_dispatcher(COUNTS)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        with self.assertRaises(ValueError):
            adapter.list_offers(regions=["不存在"])

    def test_offers_null_counts_raise(self):
        regions = {
            "code": "Success",
            "data": [
                {
                    "region_sign": "west-B",
                    "region_name": "西北B区",
                    "data_center": "westDC3",
                    "visible": "all",
                    "used_for": "all",
                }
            ],
        }
        counts = {"west-B": {"code": "Success", "data": None}}
        fetch, _ = make_region_dispatcher(counts, regions)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        with self.assertRaises(AdapterError):
            adapter.list_offers()


class MachineTests(unittest.TestCase):
    def test_machines_pagination(self):
        regions = {
            "code": "Success",
            "data": [
                {
                    "region_sign": "west-B",
                    "region_name": "西北B区",
                    "data_center": "westDC3",
                    "visible": "all",
                    "used_for": "all",
                }
            ],
        }
        pages = {
            1: {
                "code": "Success",
                "data": {
                    "result_total": 2,
                    "max_page": 2,
                    "page_index": 1,
                    "list": [host("m-1", 2)],
                },
            },
            2: {
                "code": "Success",
                "data": {
                    "result_total": 2,
                    "max_page": 2,
                    "page_index": 2,
                    "list": [host("m-2", 1)],
                },
            },
        }
        fetch, calls = make_machine_dispatcher(regions, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offers = adapter.list_machines(
            region="西北B区", gpu_model="RTX 4090", page_size=1
        )
        self.assertEqual([o.machine_id for o in offers], ["m-1", "m-2"])
        machine_calls = [
            c for c in calls if c[1].endswith("/user/machine/list")
        ]
        self.assertEqual(
            [c[2]["page_index"] for c in machine_calls], [1, 2]
        )

    def test_machines_filters_idle_and_offline(self):
        fixture = json.loads(
            (FIXTURES / "autodl_machines.json").read_text(encoding="utf-8")
        )
        regions = REGIONS
        pages = {1: fixture}
        fetch, _ = make_machine_dispatcher(regions, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offers = adapter.list_machines(
            region="西北B区", gpu_model="RTX 4090", min_idle=2
        )
        self.assertEqual([o.machine_id for o in offers], ["m-1"])

    def test_machines_price_and_extra(self):
        fixture = json.loads(
            (FIXTURES / "autodl_machines.json").read_text(encoding="utf-8")
        )
        fetch, _ = make_machine_dispatcher(
            REGIONS, CATALOG, {1: fixture}
        )
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offer = adapter.list_machines(
            region="西北B区", gpu_model="RTX 4090"
        )[0]
        self.assertEqual(offer.price_per_hour, 2.5)
        self.assertEqual(offer.extra["machine_alias"], "西北B区 / 727机")
        self.assertEqual(
            offer.extra["cpu_name"], "Intel Xeon Gold 6248R"
        )
        self.assertEqual(offer.extra["highest_cuda_version"], "12.8")

    def test_machines_machine_filters(self):
        pages = {
            1: {
                "code": "Success",
                "data": {
                    "result_total": 4,
                    "max_page": 1,
                    "page_index": 1,
                    "list": [
                        host(
                            "m-1",
                            1,
                            price=2000,
                            mem_per_gpu=32 * 1024 ** 3,
                            highest_cuda_version="12.8",
                        ),
                        host(
                            "m-2",
                            1,
                            price=1500,
                            mem_per_gpu=16 * 1024 ** 3,
                            highest_cuda_version="12.8",
                        ),
                        host(
                            "m-3",
                            1,
                            price=3000,
                            mem_per_gpu=32 * 1024 ** 3,
                            highest_cuda_version="12.8",
                        ),
                        host(
                            "m-4",
                            1,
                            price=2000,
                            mem_per_gpu=32 * 1024 ** 3,
                            highest_cuda_version="11.8",
                        ),
                    ],
                },
            }
        }
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offers = adapter.list_machines(
            region="西北B区",
            gpu_model="RTX 4090",
            min_idle=0,
            max_price=2.0,
            min_vram_gb=24,
            min_ram_gb=32,
            min_cuda="12.0",
        )
        self.assertEqual([o.machine_id for o in offers], ["m-1"])

    def test_machines_each_filter_is_independent(self):
        pages = {
            1: {
                "code": "Success",
                "data": {
                    "result_total": 4,
                    "max_page": 1,
                    "page_index": 1,
                    "list": [
                        host(
                            "m-1",
                            1,
                            price=2000,
                            mem_per_gpu=32 * 1024 ** 3,
                            highest_cuda_version="12.8",
                        ),
                        host(
                            "m-2",
                            1,
                            price=1500,
                            mem_per_gpu=16 * 1024 ** 3,
                            highest_cuda_version="12.8",
                        ),
                        host(
                            "m-3",
                            1,
                            price=3000,
                            mem_per_gpu=32 * 1024 ** 3,
                            highest_cuda_version="12.8",
                        ),
                        host(
                            "m-4",
                            1,
                            price=2000,
                            mem_per_gpu=32 * 1024 ** 3,
                            highest_cuda_version="11.8",
                        ),
                    ],
                },
            }
        }
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )

        def ids(**filters):
            return [
                o.machine_id
                for o in adapter.list_machines(
                    region="西北B区",
                    gpu_model="RTX 4090",
                    min_idle=0,
                    **filters,
                )
            ]

        self.assertEqual(
            ids(max_price=2.0), ["m-2", "m-1", "m-4"]
        )
        self.assertEqual(
            ids(min_ram_gb=32), ["m-1", "m-4", "m-3"]
        )
        self.assertEqual(
            ids(min_cuda="12.0"), ["m-2", "m-1", "m-3"]
        )
        self.assertEqual(
            ids(min_vram_gb=48), []
        )

    def test_machines_filters_exclude_missing_metadata(self):
        pages = {
            1: {
                "code": "Success",
                "data": {
                    "result_total": 2,
                    "max_page": 1,
                    "page_index": 1,
                    "list": [
                        host("m-1", 1, price=None),
                        host("m-2", 1, price=2000),
                    ],
                },
            }
        }
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        self.assertEqual(
            [
                o.machine_id
                for o in adapter.list_machines(
                    region="西北B区",
                    gpu_model="RTX 4090",
                    min_idle=0,
                    max_price=2.5,
                )
            ],
            ["m-2"],
        )
        self.assertEqual(
            [
                o.machine_id
                for o in adapter.list_machines(
                    region="西北B区",
                    gpu_model="RTX 4090",
                    min_idle=0,
                    min_ram_gb=8,
                )
            ],
            [],
        )
        self.assertEqual(
            [
                o.machine_id
                for o in adapter.list_machines(
                    region="西北B区",
                    gpu_model="RTX 4090",
                    min_idle=0,
                    min_cuda="12.0",
                )
            ],
            [],
        )

    def test_machines_invalid_filters_raise(self):
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, {})
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        for filters in (
            {"max_price": -1},
            {"min_vram_gb": -1},
            {"min_ram_gb": -1},
            {"min_cuda": "abc"},
        ):
            with self.subTest(filters=filters):
                with self.assertRaises(ValueError):
                    adapter.list_machines(
                        region="西北B区",
                        gpu_model="RTX 4090",
                        min_idle=0,
                        **filters,
                    )

    def test_machines_unknown_region_raises(self):
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, {})
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        with self.assertRaises(ValueError):
            adapter.list_machines(region="不存在", gpu_model="RTX 4090")

    def test_machines_max_pages_raises(self):
        pages = {
            1: {
                "code": "Success",
                "data": {
                    "result_total": 5,
                    "max_page": 5,
                    "page_index": 1,
                    "list": [host("m-1", 2)],
                },
            }
        }
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(
                region="西北B区",
                gpu_model="RTX 4090",
                page_size=1,
                max_pages=1,
            )

    def test_machines_null_data_raises(self):
        pages = {1: {"code": "Success", "data": None}}
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(
                region="西北B区", gpu_model="RTX 4090"
            )

    def test_machines_filters_unrentable_states(self):
        pages = {
            1: {
                "code": "Success",
                "data": {
                    "result_total": 3,
                    "max_page": 1,
                    "page_index": 1,
                    "list": [
                        host("m-1", 2),
                        host("m-2", 2, online=4),
                        host(
                            "m-3",
                            2,
                            max_instance_num=1,
                            binding_instance_num=1,
                        ),
                    ],
                },
            }
        }
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offers = adapter.list_machines(
            region="西北B区", gpu_model="RTX 4090"
        )
        self.assertEqual([o.machine_id for o in offers], ["m-1"])

    def test_machines_dirty_machine_raises(self):
        pages = {
            1: {
                "code": "Success",
                "data": {
                    "result_total": 1,
                    "max_page": 1,
                    "page_index": 1,
                    "list": [
                        {
                            "gpu_name": "RTX 4090",
                            "gpu_idle_num": 1,
                            "gpu_number": 4,
                        }
                    ],
                },
            }
        }
        fetch, _ = make_machine_dispatcher(REGIONS, CATALOG, pages)
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        with self.assertRaises(AdapterError):
            adapter.list_machines(region="西北B区", gpu_model="RTX 4090")


def routed_adapter(routes, token="tok", clock=None):
    calls = []

    def fetch(method, url, headers, payload, timeout):
        calls.append((method, url, headers, payload, timeout))
        path = url.split("https://www.autodl.com/api/v1", 1)[1]
        if path not in routes:
            raise AssertionError(f"unexpected path: {path}")
        response = routes[path]
        if isinstance(response, Exception):
            raise response
        return response

    adapter = AutoDLAdapter(
        token=token,
        fetch=fetch,
        clock=clock,
        env={},
    )
    return adapter, calls


def image_tree():
    return {
        "code": "Success",
        "data": [
            {
                "label_name": "PyTorch",
                "children": [
                    {
                        "label_name": {
                            "uuid": "img-base",
                            "cpu_arch": "x86",
                            "chip_corp": "nvidia",
                            "v": "12.4",
                        }
                    }
                ],
            }
        ],
    }


def models_response():
    return {
        "code": "Success",
        "data": [
            {
                "gpu_name": "RTX 4090",
                "gpu_memory": 25769803776,
                "gpu_series_type": "NVIDIA-Ada",
                "chip_corp": "nvidia",
                "cpu_arch": "x86",
            },
            {
                "gpu_name": "RTX 4090D",
                "gpu_memory": 25769803776,
                "gpu_series_type": "NVIDIA-Ada",
                "chip_corp": "nvidia",
                "cpu_arch": "x86",
            },
        ],
    }


class OrderPrepTests(unittest.TestCase):
    def test_list_images_flattens_and_filters(self):
        adapter, calls = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/image/all": image_tree(),
                "/image/private/get": {
                    "code": "Success",
                    "data": [
                        {
                            "image_uuid": "img-private",
                            "name": "my env",
                            "cuda_v": "12.1",
                            "cpu_arch": "x86",
                            "chip_corp": "nvidia",
                        },
                        {
                            "image_uuid": "img-bad",
                            "name": "other arch",
                            "cuda_v": "12.1",
                            "cpu_arch": "arm",
                            "chip_corp": "nvidia",
                        },
                    ],
                },
            }
        )
        images = adapter.list_images(gpu_model="RTX 4090")
        self.assertEqual(
            [image.id for image in images],
            ["base:img-base", "private:img-private"],
        )
        self.assertEqual(images[0].label, "PyTorch / 12.4")
        self.assertEqual(images[1].label, "我的镜像 / my env")
        self.assertEqual(images[1].kind, "private")
        self.assertTrue(
            any(
                call[3] == {"cpu_arch": ["x86"], "chip_corp": ["nvidia"]}
                for call in calls
                if call[1].endswith("/image/all")
            )
        )

    def test_list_images_requires_arch_and_chip(self):
        adapter, _ = routed_adapter(
            {
                "/machine/gpu_type": {
                    "code": "Success",
                    "data": [{"gpu_name": "X"}],
                }
            }
        )
        with self.assertRaises(AdapterError):
            adapter.list_images(gpu_model="X")

    def test_search_candidates_cross_region(self):
        adapter, calls = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/user/machine/list": {
                    "code": "Success",
                    "data": {
                        "result_total": 2,
                        "list": [
                            {
                                "machine_id": "m-2",
                                "gpu_name": "RTX 4090",
                                "gpu_idle_num": 2,
                                "gpu_number": 8,
                                "on_line": 1,
                                "payg_price": 3000,
                                "region_name": "西北B区",
                                "region_sign": "west-B",
                            },
                            {
                                "machine_id": "m-1",
                                "gpu_name": "RTX 4090",
                                "gpu_idle_num": 4,
                                "gpu_number": 8,
                                "on_line": 1,
                                "payg_price": 2500,
                                "region_name": "西北B区",
                                "region_sign": "west-B",
                            },
                        ],
                    },
                },
            }
        )
        offers = adapter.search_candidates(
            gpu_model="RTX 4090", count=2
        )
        self.assertEqual(
            [offer.machine_id for offer in offers], ["m-1", "m-2"]
        )
        self.assertEqual(offers[0].free, 4)
        self.assertAlmostEqual(offers[0].price_per_hour, 2.5)
        payload = [
            call[3]
            for call in calls
            if call[1].endswith("/user/machine/list")
        ][0]
        self.assertEqual(payload["region_sign_list"], [])
        self.assertEqual(payload["gpu_idle_num"], 2)

    def test_search_candidates_region_filter(self):
        adapter, calls = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/region/list": {
                    "code": "Success",
                    "data": [
                        {
                            "region_sign": "west-B",
                            "region_name": "西北B区",
                            "data_center": "westDC3",
                            "visible": "all",
                            "used_for": "all",
                        }
                    ],
                },
                "/user/machine/list": {
                    "code": "Success",
                    "data": {"result_total": 0, "list": []},
                },
            }
        )
        self.assertEqual(
            adapter.search_candidates(
                gpu_model="RTX 4090", count=1, region="西北B区"
            ),
            [],
        )
        payload = [
            call[3]
            for call in calls
            if call[1].endswith("/user/machine/list")
        ][0]
        self.assertEqual(payload["region_sign_list"], ["west-B"])

    def test_search_candidates_filters_constraints(self):
        adapter, _ = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/user/machine/list": {
                    "code": "Success",
                    "data": {
                        "result_total": 4,
                        "list": [
                            host(
                                "m-1",
                                1,
                                price=2000,
                                mem_per_gpu=32 * 1024 ** 3,
                                highest_cuda_version="12.8",
                            ),
                            host(
                                "m-2",
                                1,
                                price=1500,
                                mem_per_gpu=16 * 1024 ** 3,
                                highest_cuda_version="12.8",
                            ),
                            host(
                                "m-3",
                                1,
                                price=3000,
                                mem_per_gpu=32 * 1024 ** 3,
                                highest_cuda_version="12.8",
                            ),
                            host(
                                "m-4",
                                1,
                                price=2000,
                                mem_per_gpu=32 * 1024 ** 3,
                                highest_cuda_version="11.8",
                            ),
                        ],
                    },
                },
            }
        )
        offers = adapter.search_candidates(
            gpu_model="RTX 4090",
            count=1,
            max_card_price=2.0,
            min_vram_gb=24,
            min_ram_gb=32,
            min_cuda="12.0",
        )
        self.assertEqual(
            [offer.machine_id for offer in offers], ["m-1"]
        )

    def test_search_candidates_filters_machine_ids(self):
        adapter, _ = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/user/machine/list": {
                    "code": "Success",
                    "data": {
                        "result_total": 2,
                        "list": [
                            host("m-1", 1, price=2000),
                            host("m-2", 1, price=3000),
                        ],
                    },
                },
            }
        )
        offers = adapter.search_candidates(
            gpu_model="RTX 4090",
            count=1,
            machine_ids=("m-2",),
        )
        self.assertEqual(
            [offer.machine_id for offer in offers], ["m-2"]
        )

    def test_search_candidates_excludes_missing_metadata(self):
        adapter, _ = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/user/machine/list": {
                    "code": "Success",
                    "data": {
                        "result_total": 2,
                        "list": [
                            host("m-1", 1),
                            host(
                                "m-2",
                                1,
                                price=2000,
                                mem_per_gpu=32 * 1024 ** 3,
                                highest_cuda_version="12.8",
                            ),
                        ],
                    },
                },
            }
        )

        def ids(**filters):
            return [
                offer.machine_id
                for offer in adapter.search_candidates(
                    gpu_model="RTX 4090", count=1, **filters
                )
            ]

        self.assertEqual(ids(max_card_price=2.0), ["m-2"])
        self.assertEqual(ids(min_ram_gb=8), ["m-2"])
        self.assertEqual(ids(min_cuda="12.0"), ["m-2"])

    def test_search_candidates_invalid_filters_raise(self):
        adapter, _ = routed_adapter(
            {"/machine/gpu_type": models_response()}
        )
        for filters in (
            {"max_card_price": -1},
            {"min_vram_gb": -1},
            {"min_ram_gb": -1},
            {"min_cuda": "abc"},
        ):
            with self.subTest(filters=filters):
                with self.assertRaises(ValueError):
                    adapter.search_candidates(
                        gpu_model="RTX 4090", count=1, **filters
                    )

    def test_preview_order_validates_price(self):
        adapter, calls = routed_adapter(
            {
                "/order/price/preview": {
                    "code": "Success",
                    "data": {"origin_price": 4200, "expand_data_disk": 0},
                }
            }
        )
        quote = adapter.preview_order(machine_id="m-1", count=2)
        self.assertAlmostEqual(quote.hourly_total, 4.2)
        self.assertEqual(quote.price_info["origin_price"], 4200)
        payload = [
            call[3]
            for call in calls
            if call[1].endswith("/order/price/preview")
        ][0]
        self.assertEqual(payload["num"], 2)
        self.assertEqual(payload["machine_id"], "m-1")

    def test_preview_order_rejects_bad_price(self):
        for value in (None, 0, -1, "NaN", "bad"):
            with self.subTest(value=value):
                adapter, _ = routed_adapter(
                    {
                        "/order/price/preview": {
                            "code": "Success",
                            "data": {"origin_price": value},
                        }
                    }
                )
                with self.assertRaises(AdapterError):
                    adapter.preview_order(machine_id="m-1", count=1)

    def test_list_instances_paginates(self):
        responses = [
            {
                "code": "Success",
                "data": {
                    "result_total": 2,
                    "list": [
                        {
                            "uuid": "u-1",
                            "name": "cloudgpu-1",
                            "status": "running",
                            "gpu_name": "RTX 4090",
                            "req_gpu_amount": 1,
                            "region_name": "西北B区",
                            "machine_id": "m-1",
                        }
                    ],
                },
            },
            {
                "code": "Success",
                "data": {
                    "result_total": 2,
                    "list": [
                        {
                            "uuid": "u-2",
                            "name": "cloudgpu-2",
                            "status": "shutdown",
                            "gpu_name": "RTX 4090",
                            "req_gpu_amount": 2,
                            "region_name": "西北B区",
                            "machine_id": "m-2",
                        }
                    ],
                },
            },
        ]

        def fetch(method, url, headers, payload, timeout):
            self.assertTrue(url.endswith("/instance"))
            return responses.pop(0)

        adapter = AutoDLAdapter(token="tok", fetch=fetch, env={})
        rows = adapter.list_instances(page_size=1)
        self.assertEqual([row.uuid for row in rows], ["u-1", "u-2"])
        self.assertEqual(rows[1].gpu_count, 2)
        self.assertEqual(rows[1].region, "西北B区")

    def test_list_instances_parses_deadline(self):
        response = {
            "code": "Success",
            "data": {
                "result_total": 1,
                "list": [{
                    "uuid": "u-1",
                    "name": "a",
                    "status": "running",
                    "deadline": "2027-07-01T00:00:00Z",
                }],
            },
        }
        adapter = AutoDLAdapter(
            token="tok", fetch=lambda *args: response, env={}
        )
        row = adapter.list_instances()[0]
        self.assertEqual(row.deadline, "2027-07-01T00:00:00Z")

    def test_list_instances_duplicate_uuid_raises(self):
        responses = [
            {
                "code": "Success",
                "data": {
                    "result_total": 2,
                    "list": [
                        {"uuid": "u-1", "name": "a", "status": "running"}
                    ],
                },
            },
            {
                "code": "Success",
                "data": {
                    "result_total": 2,
                    "list": [
                        {"uuid": "u-1", "name": "a", "status": "running"}
                    ],
                },
            },
        ]

        def fetch(method, url, headers, payload, timeout):
            return responses.pop(0)

        adapter = AutoDLAdapter(token="tok", fetch=fetch, env={})
        with self.assertRaises(AdapterError):
            adapter.list_instances(page_size=1)


class CreateOrderTests(unittest.TestCase):
    def make(self, response):
        return routed_adapter(
            {"/order/instance/create/payg": response}
        )

    def image(self):
        from cloudgpu.adapters.autodl import AutoDLImage

        return AutoDLImage(
            id="base:img",
            label="PyTorch / 12.4",
            kind="base",
            uuid="img",
            cuda="12.4",
            cpu_arch="x86",
            chip_corp="nvidia",
            raw={},
        )

    def test_create_payg_order_payload_and_uuid(self):
        adapter, calls = self.make(
            {"code": "Success", "data": "instance-uuid"}
        )
        result = adapter.create_payg_order(
            machine_id="m-1",
            count=2,
            image=self.image(),
            instance_name="cloudgpu-1",
            price_info={"origin_price": 4200},
        )
        self.assertEqual(result, "instance-uuid")
        payload = calls[0][3]
        info = payload["instance_info"]
        self.assertEqual(info["machine_id"], "m-1")
        self.assertEqual(info["req_gpu_amount"], 2)
        self.assertEqual(info["instance_name"], "cloudgpu-1")
        self.assertEqual(info["base_image_uuid"], "img")
        self.assertEqual(info["private_image_uuid"], "")
        self.assertEqual(
            payload["price_info"], {"origin_price": 4200}
        )

    def test_sold_out_maps_to_rejected(self):
        adapter, _ = self.make(
            {
                "code": "MachineGpuNumUpdateFailed",
                "msg": "sold out",
            }
        )
        with self.assertRaises(OrderRejectedError) as ctx:
            adapter.create_payg_order(
                machine_id="m-1",
                count=1,
                image=self.image(),
                instance_name="cloudgpu-1",
                price_info={"origin_price": 4200},
            )
        self.assertEqual(ctx.exception.kind, "sold_out")

    def test_rejected_code_maps(self):
        adapter, _ = self.make(
            {"code": "NoPermission", "msg": "no"}
        )
        with self.assertRaises(OrderRejectedError) as ctx:
            adapter.create_payg_order(
                machine_id="m-1",
                count=1,
                image=self.image(),
                instance_name="cloudgpu-1",
                price_info={"origin_price": 4200},
            )
        self.assertEqual(ctx.exception.kind, "rejected")
        self.assertEqual(ctx.exception.code, "NoPermission")

    def test_transport_error_is_uncertain(self):
        adapter, _ = self.make(TimeoutError("timeout"))
        with self.assertRaises(OrderUncertainError):
            adapter.create_payg_order(
                machine_id="m-1",
                count=1,
                image=self.image(),
                instance_name="cloudgpu-1",
                price_info={"origin_price": 4200},
            )

    def test_empty_uuid_is_uncertain(self):
        adapter, _ = self.make(
            {"code": "Success", "data": None}
        )
        with self.assertRaises(OrderUncertainError):
            adapter.create_payg_order(
                machine_id="m-1",
                count=1,
                image=self.image(),
                instance_name="cloudgpu-1",
                price_info={"origin_price": 4200},
            )

    def test_search_candidates_skips_offline_bad_rows(self):
        adapter, _ = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/user/machine/list": {
                    "code": "Success",
                    "data": {
                        "result_total": 1,
                        "list": [
                            {
                                "machine_id": "m-offline",
                                "gpu_name": "RTX 4090",
                                "gpu_idle_num": "bad",
                                "gpu_number": "bad",
                                "on_line": 3,
                                "payg_price": "bad",
                            }
                        ],
                    },
                },
            }
        )
        self.assertEqual(
            adapter.search_candidates(
                gpu_model="RTX 4090", count=1
            ),
            [],
        )

    def test_search_candidates_online_bad_row_raises(self):
        adapter, _ = routed_adapter(
            {
                "/machine/gpu_type": models_response(),
                "/user/machine/list": {
                    "code": "Success",
                    "data": {
                        "result_total": 1,
                        "list": [
                            {
                                "machine_id": "m-online",
                                "gpu_name": "RTX 4090",
                                "gpu_idle_num": "bad",
                                "gpu_number": 8,
                                "on_line": 1,
                            }
                        ],
                    },
                },
            }
        )
        with self.assertRaises(AdapterError):
            adapter.search_candidates(
                gpu_model="RTX 4090", count=1
            )

    def test_authorize_failed_maps(self):
        adapter, _ = self.make(
            {"code": "AuthorizeFailed", "msg": "auth"}
        )
        with self.assertRaises(AuthFailedError):
            adapter.create_payg_order(
                machine_id="m-1",
                count=1,
                image=self.image(),
                instance_name="cloudgpu-1",
                price_info={"origin_price": 4200},
            )

    def test_non_dict_response_is_uncertain(self):
        adapter, _ = self.make([])
        with self.assertRaises(OrderUncertainError):
            adapter.create_payg_order(
                machine_id="m-1",
                count=1,
                image=self.image(),
                instance_name="cloudgpu-1",
                price_info={"origin_price": 4200},
            )

    def test_missing_code_is_uncertain(self):
        adapter, _ = self.make({"msg": "weird"})
        with self.assertRaises(OrderUncertainError):
            adapter.create_payg_order(
                machine_id="m-1",
                count=1,
                image=self.image(),
                instance_name="cloudgpu-1",
                price_info={"origin_price": 4200},
            )


class PricePlanTests(unittest.TestCase):
    def test_machine_price_plans(self):
        fixture = json.loads(
            (FIXTURES / "autodl_machines.json").read_text(
                encoding="utf-8"
            )
        )
        item = copy.deepcopy(fixture["data"]["list"][0])
        item["machine_sku_info"] = [
            {
                "type": "payg",
                "current_price": 2190,
                "level_config": [
                    {"level_name": "normal_user", "discounted_price": 2190},
                    {"level_name": "member_user", "discounted_price": 2080},
                ],
            },
            {
                "type": "daily",
                "current_price": 49000,
                "level_config": [
                    {"level_name": "normal_user", "discounted_price": 49000},
                    {"level_name": "member_user", "discounted_price": 46550},
                ],
            },
            {
                "type": "monthly",
                "current_price": 1196000,
                "level_config": [
                    {"level_name": "normal_user", "discounted_price": 1196000},
                    {"level_name": "member_user", "discounted_price": 1136200},
                ],
            },
        ]
        fixture["data"]["list"] = [item]
        fixture["data"]["result_total"] = 1
        fetch, _ = make_machine_dispatcher(
            REGIONS, CATALOG, {1: fixture}
        )
        adapter = AutoDLAdapter(
            token="tok", env={}, fetch=fetch, clock=fixed_clock
        )
        offer = adapter.list_machines(
            region="西北B区", gpu_model="RTX 4090"
        )[0]
        self.assertEqual(offer.price_per_hour, 2.08)
        plans = {
            plan["unit"]: plan
            for plan in offer.extra["price_plans"]
        }
        self.assertEqual(plans["hour"]["price"], 2.08)
        self.assertEqual(plans["day"]["price"], 46.55)
        self.assertEqual(plans["month"]["price"], 1136.2)


class MachineUrlTests(unittest.TestCase):
    def test_machine_create_url(self):
        self.assertEqual(
            _machine_create_url(
                {"region_sign": "west-C"}, "abc123"
            ),
            "https://www.autodl.com/create/west-C/abc123/1/payg",
        )

    def test_machine_create_url_fallback(self):
        self.assertEqual(
            _machine_create_url({}, "abc123"),
            "https://www.autodl.com/market/list",
        )


class LifecycleTests(unittest.TestCase):
    def test_power_off_posts_instance_uuid(self):
        adapter, calls = make_adapter({"code": "Success", "data": {}})
        result = adapter.power_off("inst-1")
        self.assertEqual(result, {})
        method, url, headers, payload, _ = calls[0]
        self.assertEqual(method, "POST")
        self.assertTrue(url.endswith("/api/v1/instance/power_off"))
        self.assertEqual(payload, {"instance_uuid": "inst-1"})
        self.assertEqual(headers["Authorization"], "tok")

    def test_power_on_posts_instance_uuid(self):
        adapter, calls = make_adapter({"code": "Success", "data": {}})
        adapter.power_on("inst-1")
        self.assertTrue(calls[0][1].endswith("/instance/power_on"))
        self.assertEqual(calls[0][3], {"instance_uuid": "inst-1"})

    def test_power_off_requires_uuid(self):
        adapter, _ = make_adapter({"code": "Success", "data": {}})
        with self.assertRaises(ValueError):
            adapter.power_off("")

    def test_wallet_balance_rejects_missing_assets(self):
        adapter, _ = make_adapter({
            "code": "Success",
            "data": {"voucher_balance": 0},
        })
        with self.assertRaises(AdapterError):
            adapter.wallet_balance()

    def test_wallet_balance_gets_wallet(self):
        adapter, calls = make_adapter({
            "code": "Success",
            "data": {"assets": 12345, "voucher_balance": 5000},
        })
        data = adapter.wallet_balance()
        self.assertEqual(data["assets"], 12345)
        self.assertEqual(calls[0][0], "GET")
        self.assertTrue(calls[0][1].endswith("/api/v1/wallet/balance"))
