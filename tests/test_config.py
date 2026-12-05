import json
import tempfile
import unittest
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
            config.targets[3].options["gpu"], "4090"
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
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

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
            with self.assertRaises(ConfigError):
                load_config(write_config(tmp, data))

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
        self.assertEqual(options["gpu"], "4090")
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
        self.assertEqual(options["gpu"], "4090")
        self.assertEqual(options["region"], "广东")

    def test_gongji_invalid_fields_raise(self):
        cases = [
            ("gpu", ["4090", "A100"]),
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
        self.assertEqual(options["gpu"], "4090")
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
        self.assertEqual(options["gpu"], "4090")
        self.assertEqual(options["region"], "13区")

    def test_matpool_invalid_fields_raise(self):
        cases = [
            ("gpu", ["4090", "A100"]),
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
        self.assertEqual(options["gpu"], "A100")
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
        self.assertEqual(options["gpu"], "A100")
        self.assertEqual(options["region"], "西北")

    def test_gpugeek_invalid_fields_raise(self):
        cases = [
            ("gpu", ["A100", "4090"]),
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

    def test_missing_or_invalid_json_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                load_config(Path(tmp) / "missing.json")
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(path)
