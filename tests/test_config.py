import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from cloudgpu.config import AppConfig, ConfigError, TargetConfig, load_config


def write_config(directory, data):
    path = Path(directory) / "config.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def base_config():
    return {
        "interval": 30,
        "jitter": 5,
        "state_file": "~/.cloudgpu/state.json",
        "notify": ["terminal"],
        "platforms": {
            "autodl": {"token_file": "~/.cloudgpu/autodl.token"},
            "gpushare": {"token_file": "~/.cloudgpu/gpushare.token"},
        },
        "targets": [
            {
                "name": "mornai-4090",
                "platform": "mornai",
                "kind": "cloud",
                "gpu": ["4090"],
                "min_free": 1,
            },
            {
                "name": "autodl-region",
                "platform": "autodl",
                "scope": "region",
                "regions": ["北京B区"],
                "gpu": ["4090"],
                "min_free": 1,
            },
            {
                "name": "autodl-machine",
                "platform": "autodl",
                "scope": "machine",
                "region": "北京B区",
                "gpu": "RTX 4090D",
                "min_free": 1,
            },
            {
                "name": "gpushare-4090",
                "platform": "gpushare",
                "gpu": "4090",
                "region": "西北",
                "min_free": 1,
                "max_price": 3.0,
                "min_vram": 40,
                "min_ram": 16,
                "min_cuda": "12.4",
            },
        ],
    }


class ConfigLoadTests(unittest.TestCase):
    def test_valid_three_platform_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, base_config()))
        self.assertIsInstance(config, AppConfig)
        self.assertEqual(config.interval, 30.0)
        self.assertEqual(config.jitter, 5.0)
        self.assertEqual(config.notify, ("terminal",))
        self.assertEqual(len(config.targets), 4)
        self.assertEqual(
            config.platforms["autodl"]["token_file"],
            "~/.cloudgpu/autodl.token",
        )
        self.assertEqual(config.targets[0].options["kind"], "cloud")
        self.assertEqual(
            config.targets[1].options["regions"], ("北京B区",)
        )
        self.assertEqual(
            config.targets[2].options["regions"], ("北京B区",)
        )
        self.assertEqual(
            config.targets[3].options["gpu"], ("4090",)
        )
        self.assertEqual(config.targets[3].options["max_price"], 3.0)

    def test_target_notify_override(self):
        data = base_config()
        data["targets"][1]["notify"] = ["terminal", "wecom"]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        self.assertEqual(
            config.targets[1].notify, ("terminal", "wecom")
        )
        self.assertIsNone(config.targets[0].notify)

    def test_duplicate_name_raises(self):
        data = base_config()
        data["targets"][1]["name"] = data["targets"][0]["name"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_unknown_platform_field_raises(self):
        data = base_config()
        data["targets"][0]["unknown"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_unknown_top_level_and_platform_raise(self):
        data = base_config()
        data["unknown"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))
        data = base_config()
        data["targets"][0]["platform"] = "unknown"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))
        data = base_config()
        data["platforms"]["autodl"]["unknown"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_empty_targets_raises(self):
        data = base_config()
        data["targets"] = []
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_invalid_global_values_raise(self):
        cases = [
            ("interval", 4),
            ("jitter", -1),
            ("notify", ["sms"]),
            ("state_file", ""),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                data = base_config()
                data[key] = value
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))
        data = base_config()
        data["targets"][0]["min_free"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_credential_fields_rejected(self):
        data = base_config()
        data["token"] = "secret"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))
        data = base_config()
        data["targets"][0]["password"] = "secret"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_mornai_and_autodl_shapes(self):
        data = base_config()
        data["targets"][0]["kind"] = "both"
        data["targets"][1]["scope"] = "machine"
        data["targets"][1]["regions"] = ["北京B区", "北京A区"]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

        data = base_config()
        data["targets"][2]["gpu"] = ["RTX 4090D", "RTX 5090"]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        self.assertEqual(
            config.targets[2].options["gpu"],
            ("RTX 4090D", "RTX 5090"),
        )

    def test_gpushare_validation(self):
        data = base_config()
        data["targets"][3]["min_cuda"] = "abc"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

        data = base_config()
        data["targets"][3]["max_price"] = -1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

        data = base_config()
        data["targets"][3]["gpu"] = ["4090", "A100"]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        self.assertEqual(
            config.targets[3].options["gpu"], ("4090", "A100")
        )

    def test_gongji_target_fields(self):
        data = base_config()
        data["platforms"]["gongji"] = {
            "token_file": "~/.cloudgpu/gongji.token"
        }
        data["targets"] = [
            {
                "name": "gongji-4090",
                "platform": "gongji",
                "gpu": "4090",
                "region": "广东",
                "min_free": 1,
                "max_price": 3,
                "min_vram": 24,
                "min_ram": 16,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        options = config.targets[0].options
        self.assertEqual(options["gpu"], ("4090",))
        self.assertEqual(options["region"], "广东")
        self.assertEqual(options["min_free"], 1)
        self.assertEqual(options["max_price"], 3.0)
        self.assertEqual(options["min_vram"], 24.0)
        self.assertEqual(options["min_ram"], 16.0)
        self.assertEqual(
            config.platforms["gongji"]["token_file"],
            "~/.cloudgpu/gongji.token",
        )

    def test_gongji_accepts_single_item_lists(self):
        data = base_config()
        data["targets"] = [
            {
                "name": "gongji",
                "platform": "gongji",
                "gpu": ["4090"],
                "region": ["广东"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        options = config.targets[0].options
        self.assertEqual(options["gpu"], ("4090",))
        self.assertEqual(options["region"], "广东")

    def test_gongji_invalid_fields_raise(self):
        cases = [
            ("region", ["广东", "北京"]),
            ("max_price", -1),
            ("min_cuda", "12.4"),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                data = base_config()
                target = {
                    "name": "gongji",
                    "platform": "gongji",
                }
                target[key] = value
                data["targets"] = [target]
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_matpool_target_fields(self):
        data = base_config()
        data["targets"] = [
            {
                "name": "matpool-4090",
                "platform": "matpool",
                "gpu": "4090",
                "region": "13区",
                "min_free": 1,
                "max_price": 3,
                "min_vram": 24,
                "min_ram": 8,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        options = config.targets[0].options
        self.assertEqual(options["gpu"], ("4090",))
        self.assertEqual(options["region"], "13区")
        self.assertEqual(options["max_price"], 3.0)
        self.assertEqual(options["min_vram"], 24.0)
        self.assertEqual(options["min_ram"], 8.0)

    def test_matpool_accepts_single_item_lists(self):
        data = base_config()
        data["targets"] = [
            {
                "name": "matpool",
                "platform": "matpool",
                "gpu": ["4090"],
                "region": ["13区"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        options = config.targets[0].options
        self.assertEqual(options["gpu"], ("4090",))
        self.assertEqual(options["region"], "13区")

    def test_matpool_invalid_fields_raise(self):
        cases = [
            ("region", ["13区", "16区"]),
            ("max_price", -1),
            ("min_cuda", "12.4"),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                data = base_config()
                target = {
                    "name": "matpool",
                    "platform": "matpool",
                }
                target[key] = value
                data["targets"] = [target]
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_gpugeek_target_fields(self):
        data = base_config()
        data["targets"] = [
            {
                "name": "gpugeek-a100",
                "platform": "gpugeek",
                "gpu": "A100",
                "region": "西北",
                "min_free": 1,
                "max_price": 7,
                "min_vram": 40,
                "min_ram": 8,
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        options = config.targets[0].options
        self.assertEqual(options["gpu"], ("A100",))
        self.assertEqual(options["region"], "西北")
        self.assertEqual(options["max_price"], 7.0)
        self.assertEqual(options["min_vram"], 40.0)
        self.assertEqual(options["min_ram"], 8.0)

    def test_gpugeek_accepts_single_item_lists(self):
        data = base_config()
        data["targets"] = [
            {
                "name": "gpugeek",
                "platform": "gpugeek",
                "gpu": ["A100"],
                "region": ["西北"],
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        options = config.targets[0].options
        self.assertEqual(options["gpu"], ("A100",))
        self.assertEqual(options["region"], "西北")

    def test_gpugeek_invalid_fields_raise(self):
        cases = [
            ("region", ["西北", "北京"]),
            ("max_price", -1),
            ("min_cuda", "12.4"),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                data = base_config()
                target = {"name": "gpugeek", "platform": "gpugeek"}
                target[key] = value
                data["targets"] = [target]
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_machine_filter_accepted_for_all_platforms(self):
        data = base_config()
        data["targets"][0]["machine"] = "m-1"
        data["targets"][3]["machine"] = ["m-1", "m-2"]
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        self.assertEqual(config.targets[0].options["machine"], ("m-1",))
        self.assertEqual(
            config.targets[3].options["machine"], ("m-1", "m-2")
        )

    def test_machine_without_value_is_empty_tuple(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, base_config()))
        self.assertEqual(config.targets[0].options["machine"], ())

    def test_invalid_machine_value_raises(self):
        data = base_config()
        data["targets"][0]["machine"] = 1
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_autodl_machine_scope_filters(self):
        data = base_config()
        target = data["targets"][2]
        target.update(
            {
                "machine": ["m-1", "m-2"],
                "max_price": 2.5,
                "min_vram": 24,
                "min_ram": 32,
                "min_cuda": "12.0",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        options = config.targets[2].options
        self.assertEqual(options["machine"], ("m-1", "m-2"))
        self.assertEqual(options["max_price"], 2.5)
        self.assertEqual(options["min_vram"], 24.0)
        self.assertEqual(options["min_ram"], 32.0)
        self.assertEqual(options["min_cuda"], "12.0")

    def test_autodl_region_scope_rejects_machine_filter(self):
        data = base_config()
        data["targets"][1]["machine"] = "m-1"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_autodl_region_scope_rejects_machine_only_filters(self):
        cases = [
            ("max_price", 2.0),
            ("min_vram", 24),
            ("min_ram", 32),
            ("min_cuda", "12.0"),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                data = base_config()
                data["targets"][1][key] = value
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_autodl_machine_scope_rejects_bad_cuda(self):
        data = base_config()
        data["targets"][2]["min_cuda"] = "abc"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_parse_autodl_grab_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(
                write_config(
                    tmp,
                    {
                        "targets": [
                            {
                                "name": "a",
                                "platform": "autodl",
                                "scope": "machine",
                                "region": "西北B区",
                                "gpu": "RTX 4090",
                                "grab": {
                                    "image": "base-image-x",
                                    "count": 1,
                                    "max_hourly": 3,
                                    "max_attempts": 10,
                                    "deadline": "2026-12-06T00:00:00Z",
                                    "interval": 15,
                                    "reject_review_seconds": 300,
                                    "name_prefix": "grab",
                                },
                            }
                        ]
                    },
                )
            )
        grab = config.targets[0].options["grab"]
        self.assertEqual(grab["image"], "base-image-x")
        self.assertEqual(grab["count"], 1)
        self.assertEqual(grab["max_hourly"], 3.0)
        self.assertEqual(grab["max_attempts"], 10)
        self.assertEqual(
            grab["deadline"],
            datetime(2026, 12, 6, tzinfo=timezone.utc),
        )
        self.assertEqual(grab["interval"], 15.0)
        self.assertEqual(grab["reject_review_seconds"], 300.0)
        self.assertEqual(grab["name_prefix"], "grab")

    def test_grab_deadline_normalized_to_utc(self):
        for value, expected in [
            ("2026-12-06T00:00:00Z", datetime(2026, 12, 6, tzinfo=timezone.utc)),
            (
                "2026-12-06T08:00:00+08:00",
                datetime(2026, 12, 6, tzinfo=timezone.utc),
            ),
        ]:
            with self.subTest(value=value):
                data = base_config()
                data["targets"][2]["grab"] = {
                    "image": "i",
                    "max_hourly": 3,
                    "deadline": value,
                }
                with tempfile.TemporaryDirectory() as tmp:
                    config = load_config(write_config(tmp, data))
                deadline = config.targets[2].options["grab"]["deadline"]
                self.assertEqual(deadline, expected)
                self.assertIs(deadline.tzinfo, timezone.utc)

    def test_grab_rejects_naive_deadline(self):
        data = base_config()
        data["targets"][2]["grab"] = {
            "image": "i",
            "max_hourly": 3,
            "deadline": "2026-12-06T00:00:00",
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_grab_defaults(self):
        data = base_config()
        data["targets"][2]["grab"] = {"image": "i", "max_hourly": 3}
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, data))
        grab = config.targets[2].options["grab"]
        self.assertEqual(grab["count"], 1)
        self.assertIsNone(grab["max_attempts"])
        self.assertIsNone(grab["deadline"])
        self.assertEqual(grab["interval"], 15.0)
        self.assertEqual(grab["reject_review_seconds"], 300.0)
        self.assertEqual(grab["name_prefix"], "cloudgpu")

    def test_grab_absent_has_no_options_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, base_config()))
        self.assertNotIn("grab", config.targets[2].options)

    def test_grab_rejects_region_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(
                tmp,
                {
                    "targets": [
                        {
                            "name": "a",
                            "platform": "autodl",
                            "scope": "region",
                            "region": "x",
                            "gpu": ["y"],
                            "grab": {"image": "i", "max_hourly": 3},
                        }
                    ]
                },
            )
            with self.assertRaises(ConfigError):
                load_config(path)

    def test_grab_rejects_credentials(self):
        for key in ("token", "api_key", "Password"):
            with self.subTest(key=key):
                data = base_config()
                data["targets"][2]["grab"] = {
                    "image": "i",
                    "max_hourly": 3,
                    key: "secret",
                }
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_grab_rejects_unknown_key(self):
        data = base_config()
        data["targets"][2]["grab"] = {
            "image": "i",
            "max_hourly": 3,
            "unknown": 1,
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_grab_requires_image_and_max_hourly(self):
        cases = [
            {"max_hourly": 3},
            {"image": "i"},
            {"image": "  ", "max_hourly": 3},
            {"image": 123, "max_hourly": 3},
        ]
        for grab in cases:
            with self.subTest(grab=grab):
                data = base_config()
                data["targets"][2]["grab"] = grab
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_grab_rejects_invalid_ranges(self):
        cases = [
            ("count", 0),
            ("count", 1.5),
            ("count", True),
            ("max_hourly", 0),
            ("max_hourly", -1),
            ("max_hourly", "3"),
            ("max_attempts", 0),
            ("max_attempts", 1.5),
            ("max_attempts", True),
            ("interval", 4.9),
            ("interval", "15"),
            ("reject_review_seconds", 29),
            ("name_prefix", ""),
            ("name_prefix", "bad/name"),
            ("name_prefix", "bad name"),
            ("deadline", "not-a-date"),
            ("deadline", 123),
        ]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                data = base_config()
                grab = {"image": "i", "max_hourly": 3}
                grab[key] = value
                data["targets"][2]["grab"] = grab
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_grab_is_non_dict_raises(self):
        for value in (None, "x", 1, []):
            with self.subTest(value=value):
                data = base_config()
                data["targets"][2]["grab"] = value
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ConfigError):
                        load_config(write_config(tmp, data))

    def test_grab_rejected_for_non_autodl_platform(self):
        data = base_config()
        data["targets"][3]["grab"] = {"image": "i", "max_hourly": 3}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

    def test_missing_or_invalid_json_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(Path(tmp) / "missing.json")
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)


class MultiModelConfigTests(unittest.TestCase):
    def load_target(self, target):
        with tempfile.TemporaryDirectory() as tmp:
            return load_config(
                write_config(tmp, {"targets": [target]})
            ).targets[0]

    def test_multi_model_gpu_for_all_platforms(self):
        for platform in ("gpushare", "gongji", "matpool", "gpugeek"):
            with self.subTest(platform=platform):
                target = self.load_target({
                    "name": "a",
                    "platform": platform,
                    "gpu": ["4090", "A100"],
                })
                self.assertEqual(
                    target.options["gpu"], ("4090", "A100")
                )

    def test_autodl_machine_allows_multiple_models(self):
        target = self.load_target({
            "name": "a",
            "platform": "autodl",
            "scope": "machine",
            "region": "西北B区",
            "gpu": ["RTX 4090", "RTX 4090D"],
        })
        self.assertEqual(
            target.options["gpu"],
            ("RTX 4090", "RTX 4090D"),
        )

    def test_grab_rejects_multiple_models(self):
        with self.assertRaises(ConfigError):
            self.load_target({
                "name": "a",
                "platform": "autodl",
                "scope": "machine",
                "region": "西北B区",
                "gpu": ["RTX 4090", "RTX 4090D"],
                "grab": {"image": "i", "max_hourly": 3},
            })

    def test_gpugeek_kind(self):
        target = self.load_target({
            "name": "a",
            "platform": "gpugeek",
            "kind": "both",
        })
        self.assertEqual(target.options["kind"], "both")
        with self.assertRaises(ConfigError):
            self.load_target({
                "name": "a",
                "platform": "gpugeek",
                "kind": "bad",
            })


class AutoDLBalanceConfigTests(unittest.TestCase):
    def load(self, autodl):
        with tempfile.TemporaryDirectory() as tmp:
            return load_config(write_config(tmp, {
                "platforms": {"autodl": autodl},
                "targets": [{
                    "name": "a", "platform": "autodl",
                    "scope": "machine", "region": "西北B区",
                    "gpu": "RTX 4090",
                }],
            }))

    def test_defaults_off(self):
        cfg = self.load({"token_file": "~/.cloudgpu/autodl.token"})
        self.assertFalse(cfg.platforms["autodl"]["show_balance"])
        self.assertIsNone(cfg.platforms["autodl"]["min_balance"])
        self.assertEqual(cfg.platforms["autodl"]["expiry_days"], 3.0)

    def test_explicit_enable(self):
        cfg = self.load({
            "show_balance": True,
            "min_balance": 20,
            "expiry_days": 5,
        })
        self.assertTrue(cfg.platforms["autodl"]["show_balance"])
        self.assertEqual(cfg.platforms["autodl"]["min_balance"], 20.0)
        self.assertEqual(cfg.platforms["autodl"]["expiry_days"], 5.0)

    def test_rejects_bad_show_balance(self):
        with self.assertRaises(ConfigError):
            self.load({"show_balance": "yes"})


class ExampleConfigTests(unittest.TestCase):
    def test_gpu_example_loads(self):
        path = Path(__file__).resolve().parents[1] / "config.gpu.example.json"
        cfg = load_config(path)
        names = {target.name for target in cfg.targets}
        self.assertIn("autodl-3090-5090-4090", names)
        self.assertIn("gpugeek-bms-3090-4090-5090", names)

    def test_broad_example_loads_and_disables_alerts(self):
        path = Path(__file__).resolve().parents[1] / "config.broad.example.json"
        cfg = load_config(path)
        self.assertTrue(cfg.targets)
        self.assertTrue(all(
            target.options["alert"] is False
            for target in cfg.targets
        ))


class AlertFlagConfigTests(unittest.TestCase):
    def test_alert_defaults_true_and_can_disable(self):
        data = base_config()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(write_config(tmp, data))
        self.assertTrue(cfg.targets[0].options["alert"])
        data = base_config()
        data["targets"][0]["alert"] = False
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(write_config(tmp, data))
        self.assertFalse(cfg.targets[0].options["alert"])

    def test_alert_must_be_bool(self):
        data = base_config()
        data["targets"][0]["alert"] = "no"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))
