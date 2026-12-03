import base64
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.adapters.autodl import AutoDLAdapter
from cloudgpu.errors import AdapterError, AuthFailedError, AuthRequiredError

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
            self.assertIn("autodl.token", text)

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
