import unittest

from cloudgpu.adapters.autodl import AutoDLGpu, AutoDLRegion
from cloudgpu.config import AppConfig, TargetConfig
from cloudgpu.errors import AdapterError, AuthRequiredError
from cloudgpu.jobs import BrokenWatchJob, build_jobs
from cloudgpu.models import GpuOffer


class RecordingNotifier:
    def __init__(self, names):
        self.names = tuple(names)
        self.events = []

    def send(self, event):
        self.events.append(event)


class FakeMornAI:
    platform = "mornai"

    def __init__(self):
        self.calls = []

    def list_offers(self, *, kind=None):
        self.calls.append(kind)
        return []


class FakeAutoDL:
    platform = "autodl"

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.token_calls = 0

    def require_token(self):
        self.token_calls += 1
        if self.error == "token":
            raise AuthRequiredError("缺少 AutoDL token。autodl.token")
        return "tok"

    def list_models(self):
        return [
            AutoDLGpu("RTX 4090D", 24, None, None, None, None)
        ]

    def list_regions(self):
        return [
            AutoDLRegion(
                "bj-B1", "北京B区", "beijingDC2", "all", "all", None
            )
        ]

    def list_offers(self, *, kind=None, regions=None, models=None):
        self.calls.append(
            ("offers", kind, tuple(regions or ()), tuple(models or ()))
        )
        if self.error == "token":
            raise AuthRequiredError("缺少 AutoDL token。autodl.token")
        return []

    def list_machines(self, *, region, gpu_model, min_idle=1):
        self.calls.append(("machines", region, gpu_model, min_idle))
        return []


class FakeGpuShare:
    platform = "gpushare"

    def __init__(self):
        self.calls = []
        self.model_calls = 0
        self.region_calls = 0

    def require_token(self):
        return "tok"

    def list_models(self):
        self.model_calls += 1
        return [{"name": "NVIDIA RTX 4090", "count": 1, "min_price": 2.5}]

    def list_regions(self):
        self.region_calls += 1
        return [{"name": "西北", "count": 1}]

    def list_machines(self, **kwargs):
        self.calls.append(("machines", kwargs))
        return []


class FakeGongji:
    platform = "gongji"

    def __init__(self, error=None):
        self.error = error
        self.calls = []
        self.token_calls = 0
        self.model_calls = 0
        self.region_calls = 0

    def require_token(self):
        self.token_calls += 1
        if self.error == "token":
            raise AuthRequiredError("缺少共绩 token。gongji.token")
        return "tok"

    def list_models(self):
        self.model_calls += 1
        return [
            {
                "name": "4090 x1 (24G/16C/64G)",
                "count": 1,
                "min_price": 2.52,
            }
        ]

    def list_regions(self):
        self.region_calls += 1
        return [{"name": "广东", "count": 1}]

    def list_resources(self, **kwargs):
        self.calls.append(("resources", kwargs))
        if self.error == "token":
            raise AuthRequiredError("缺少共绩 token。gongji.token")
        return []


class FakeMatpool:
    platform = "matpool"

    def __init__(self):
        self.calls = []
        self.model_calls = 0
        self.region_calls = 0

    def list_models(self):
        self.model_calls += 1
        return [
            {
                "name": "NVIDIA GeForce RTX 4090",
                "count": 1,
                "min_price": 2.2,
            }
        ]

    def list_regions(self):
        self.region_calls += 1
        return [{"name": "13区", "count": 1}]

    def list_machines(self, **kwargs):
        self.calls.append(("machines", kwargs))
        return []


def gpugeek_offer():
    return GpuOffer(
        platform="gpugeek",
        service_kind="cloud",
        gpu_model="A100-SXM4-80G",
        display_name="A100-SXM4-80G",
        description="AMD EPYC 7763",
        gpu_memory_gb=80,
        free=0,
        total=8,
        region="西北一区",
        machine_id="qingyang-a|A100-SXM4-80G|CPU|31c|127g|80g",
        price_per_hour=6.01,
        charge_type="payg",
        url="https://gpugeek.com/computing-power-list",
        checked_at="t",
        extra={"region_name": "西北地区", "dc_id": "qingyang-a"},
    )


class FakeGPUGeek:
    platform = "gpugeek"

    def __init__(self, offers=None):
        self.calls = []
        self.scan_calls = []
        self.offers = (
            [gpugeek_offer()] if offers is None else list(offers)
        )
        self.model_calls = 0
        self.region_calls = 0

    def list_models(self, *, kind="cloud"):
        self.model_calls += 1
        return [
            {"name": "A100-SXM4-80G", "count": 1, "min_price": 6.01}
        ]

    def list_regions(self):
        self.region_calls += 1
        return [{"name": "西北一区", "count": 1}]

    def list_offers(self, **kwargs):
        if (
            kwargs.get("min_free") == 0
            and kwargs.get("gpu_model") is None
            and kwargs.get("region") is None
        ):
            self.scan_calls.append(kwargs)
            return list(self.offers)
        self.calls.append(("offers", kwargs))
        return []

    def list_bms_offers(self, **kwargs):
        self.calls.append(("bms", kwargs))
        return []


def target(name, platform, notify=None, **options):
    options.setdefault("min_free", 1)
    return TargetConfig(name, platform, options, notify)


def config(targets, platforms=None, notify=("terminal",)):
    return AppConfig(
        interval=30,
        jitter=5,
        state_file="~/.cloudgpu/state.json",
        notify=notify,
        platforms=platforms or {},
        targets=tuple(targets),
    )


class BuildJobsTests(unittest.TestCase):
    def make_jobs(self, targets, platforms=None, adapters=None):
        built = []

        def builder(names):
            notifier = RecordingNotifier(names)
            built.append(notifier)
            return notifier

        jobs = build_jobs(
            config(targets, platforms),
            adapters=adapters
            or {
                "mornai": FakeMornAI(),
                "autodl": FakeAutoDL(),
                "gpushare": FakeGpuShare(),
            },
            notifier_builder=builder,
        )
        return jobs, built

    def test_alert_false_uses_no_notifier(self):
        jobs = build_jobs(
            config([target("a", "mornai", alert=False)]),
            adapters={"mornai": FakeMornAI()},
            notifier_builder=lambda names: RecordingNotifier(names),
        )
        self.assertIsNone(jobs[0].notifier)

    def test_builds_four_jobs(self):
        auto = FakeAutoDL()
        gs = FakeGpuShare()
        jobs, _ = self.make_jobs(
            [
                target(
                    "mornai-4090",
                    "mornai",
                    kind="both",
                    gpu=("4090",),
                ),
                target(
                    "autodl-region",
                    "autodl",
                    scope="region",
                    regions=("北京B区",),
                    gpu=("4090",),
                ),
                target(
                    "autodl-machine",
                    "autodl",
                    scope="machine",
                    regions=("北京B区",),
                    gpu=("RTX 4090D",),
                ),
                target(
                    "gpushare-4090",
                    "gpushare",
                    gpu="4090",
                    region="西北",
                    max_price=3.0,
                    min_vram=40,
                    min_ram=16,
                    min_cuda="12.4",
                ),
            ],
            adapters={"mornai": FakeMornAI(), "autodl": auto, "gpushare": gs},
        )
        self.assertEqual(
            [job.name for job in jobs],
            [
                "mornai-4090",
                "autodl-region",
                "autodl-machine",
                "gpushare-4090",
            ],
        )
        self.assertEqual(jobs[0].kinds, ("cloud", "container"))
        self.assertEqual(jobs[1].kinds, ("region",))
        self.assertIn("autodl|region|北京B区|", jobs[1].reset_prefixes)
        self.assertEqual(
            jobs[2].reset_prefixes,
            ("autodl|machine|北京B区|RTX 4090D|",),
        )
        self.assertEqual(jobs[3].kinds, ("machine",))
        self.assertEqual(
            jobs[3].reset_prefixes,
            ("gpushare|machine|西北|NVIDIA RTX 4090|",),
        )

    def test_fetch_closures_use_filters(self):
        auto = FakeAutoDL()
        gs = FakeGpuShare()
        jobs, _ = self.make_jobs(
            [
                target("m", "mornai", kind="cloud", gpu=("4090",)),
                target(
                    "ar",
                    "autodl",
                    scope="region",
                    regions=("北京B区",),
                    gpu=("4090",),
                ),
                target(
                    "am",
                    "autodl",
                    scope="machine",
                    regions=("北京B区",),
                    gpu=("RTX 4090D",),
                ),
                target(
                    "g",
                    "gpushare",
                    gpu="4090",
                    region="西北",
                    max_price=3.0,
                ),
            ],
            adapters={
                "mornai": FakeMornAI(),
                "autodl": auto,
                "gpushare": gs,
            },
        )
        jobs[0].fetch_offers("cloud")
        jobs[1].fetch_offers("region")
        jobs[2].fetch_offers("machine")
        jobs[3].fetch_offers("machine")
        self.assertIn(
            ("offers", "region", ("北京B区",), ("4090",)), auto.calls
        )
        self.assertIn(("machines", "北京B区", "RTX 4090D", 1), auto.calls)
        self.assertEqual(gs.calls[0][1]["gpu_model"], "4090")
        self.assertEqual(gs.calls[0][1]["region"], "西北")
        self.assertEqual(gs.calls[0][1]["max_price"], 3.0)

    def test_notifier_build_failure_only_breaks_that_target(self):
        def builder(names):
            if "broken" in names:
                raise RuntimeError("missing webhook env")
            return RecordingNotifier(names)

        jobs = build_jobs(
            config(
                [
                    target(
                        "bad",
                        "mornai",
                        notify=("broken",),
                        gpu=("4090",),
                    ),
                    target("good", "mornai", gpu=("4090",)),
                ]
            ),
            adapters={"mornai": FakeMornAI()},
            notifier_builder=builder,
        )
        self.assertEqual(len(jobs), 2)
        self.assertIsInstance(jobs[0], BrokenWatchJob)
        self.assertIsInstance(jobs[0].error, AdapterError)
        self.assertNotIsInstance(jobs[1], BrokenWatchJob)
        self.assertEqual(jobs[1].notifier.names, ("terminal",))

    def test_target_notify_override(self):
        jobs, built = self.make_jobs(
            [
                target("a", "mornai", gpu=("4090",)),
                target(
                    "b", "mornai", notify=("terminal", "wecom"),
                    gpu=("4090",),
                ),
            ]
        )
        self.assertEqual(built[0].names, ("terminal",))
        self.assertEqual(built[1].names, ("terminal", "wecom"))

    def test_missing_token_is_deferred_to_fetch(self):
        auto = FakeAutoDL(error="token")
        jobs, _ = self.make_jobs(
            [
                target(
                    "bad", "autodl", scope="region", gpu=("4090",)
                ),
                target("good", "mornai", gpu=("4090",)),
            ],
            adapters={"autodl": auto, "mornai": FakeMornAI()},
        )
        self.assertEqual(len(jobs), 2)
        self.assertEqual(auto.token_calls, 0)
        self.assertNotIsInstance(jobs[0], BrokenWatchJob)
        with self.assertRaises(AuthRequiredError):
            jobs[0].fetch_offers("region")
        self.assertNotIsInstance(jobs[1], BrokenWatchJob)

    def test_unknown_model_or_region_yields_broken_job(self):
        jobs, _ = self.make_jobs(
            [
                target(
                    "bad", "autodl", scope="machine",
                    regions=("北京B区",), gpu=("不存在",),
                ),
                target("good", "mornai", gpu=("4090",)),
            ],
            adapters={
                "autodl": FakeAutoDL(),
                "mornai": FakeMornAI(),
            },
        )
        self.assertEqual(len(jobs), 2)
        self.assertIsInstance(jobs[0], BrokenWatchJob)
        self.assertIsInstance(jobs[0].error, AdapterError)
        with self.assertRaises(AdapterError):
            jobs[0].fetch_offers("machine")
        self.assertNotIsInstance(jobs[1], BrokenWatchJob)

        unknown_region, _ = self.make_jobs(
            [
                target(
                    "bad", "autodl", scope="machine",
                    regions=("不存在",), gpu=("RTX 4090D",),
                )
            ],
            adapters={"autodl": FakeAutoDL()},
        )
        self.assertIsInstance(unknown_region[0], BrokenWatchJob)
        with self.assertRaises(AdapterError):
            unknown_region[0].fetch_offers("machine")

        gpushare, _ = self.make_jobs(
            [target("g", "gpushare", gpu="不存在")],
            adapters={"gpushare": FakeGpuShare()},
        )
        self.assertIsInstance(gpushare[0], BrokenWatchJob)
        with self.assertRaises(AdapterError):
            gpushare[0].fetch_offers("machine")

    def test_adapter_reused_without_token_preflight(self):
        auto = FakeAutoDL()
        jobs, _ = self.make_jobs(
            [
                target(
                    "a", "autodl", scope="region", gpu=("4090",)
                ),
                target(
                    "b", "autodl", scope="region", gpu=("4090",)
                ),
            ],
            adapters={"autodl": auto},
        )
        self.assertEqual(len(jobs), 2)
        self.assertEqual(auto.token_calls, 0)
        for job in jobs:
            self.assertNotIsInstance(job, BrokenWatchJob)
            self.assertEqual(job.fetch_offers("region"), [])
        self.assertEqual(len(auto.calls), 2)

    def test_builds_gongji_job(self):
        gs = FakeGongji()
        jobs, _ = self.make_jobs(
            [
                target(
                    "gongji-4090",
                    "gongji",
                    gpu="4090",
                    region="广东",
                    max_price=3,
                    min_vram=24,
                    min_ram=16,
                )
            ],
            adapters={"gongji": gs},
        )
        job = jobs[0]
        self.assertEqual(job.kinds, ("region",))
        self.assertEqual(job.gpu_patterns, ("4090",))
        self.assertEqual(
            job.reset_prefixes,
            ("gongji|region|广东|4090 x1 (24G/16C/64G)|",),
        )
        job.fetch_offers("region")
        call = gs.calls[0][1]
        self.assertEqual(call["gpu_model"], "4090")
        self.assertEqual(call["region"], "广东")
        self.assertEqual(call["min_free"], 1)
        self.assertEqual(call["max_price"], 3)
        self.assertEqual(call["min_vram_gb"], 24)
        self.assertEqual(call["min_ram_gb"], 16)

    def test_gongji_prefix_no_filter(self):
        gs = FakeGongji()
        jobs, _ = self.make_jobs(
            [target("gongji", "gongji")],
            adapters={"gongji": gs},
        )
        self.assertEqual(
            jobs[0].reset_prefixes, ("gongji|region|",)
        )
        self.assertEqual(gs.model_calls, 0)
        self.assertEqual(gs.region_calls, 0)

    def test_gongji_prefix_region_only(self):
        gs = FakeGongji()
        jobs, _ = self.make_jobs(
            [target("gongji", "gongji", region="广东")],
            adapters={"gongji": gs},
        )
        self.assertEqual(
            jobs[0].reset_prefixes, ("gongji|region|广东|",)
        )
        self.assertEqual(gs.model_calls, 0)
        self.assertEqual(gs.region_calls, 1)

    def test_gongji_prefix_gpu_only(self):
        gs = FakeGongji()
        jobs, _ = self.make_jobs(
            [target("gongji", "gongji", gpu="4090")],
            adapters={"gongji": gs},
        )
        self.assertEqual(
            jobs[0].reset_prefixes,
            ("gongji|region|广东|4090 x1 (24G/16C/64G)|",),
        )
        self.assertEqual(gs.model_calls, 1)
        self.assertEqual(gs.region_calls, 1)

    def test_gongji_missing_token_is_deferred_to_fetch(self):
        gongji = FakeGongji(error="token")
        jobs, _ = self.make_jobs(
            [target("gongji", "gongji", gpu="4090")],
            adapters={"gongji": gongji},
        )
        self.assertEqual(gongji.token_calls, 0)
        self.assertNotIsInstance(jobs[0], BrokenWatchJob)
        with self.assertRaises(AuthRequiredError):
            jobs[0].fetch_offers("region")

    def test_gongji_unknown_model_or_region_yields_broken_job(self):
        for options in ({"gpu": "不存在"}, {"region": "不存在"}):
            with self.subTest(options=options):
                jobs, _ = self.make_jobs(
                    [target("gongji", "gongji", **options)],
                    adapters={"gongji": FakeGongji()},
                )
                self.assertIsInstance(jobs[0], BrokenWatchJob)
                self.assertIsInstance(jobs[0].error, AdapterError)
                with self.assertRaises(AdapterError):
                    jobs[0].fetch_offers("region")

    def test_builds_matpool_job(self):
        mp = FakeMatpool()
        jobs, _ = self.make_jobs(
            [
                target(
                    "matpool-4090",
                    "matpool",
                    gpu="4090",
                    region="13区",
                    max_price=3,
                    min_vram=24,
                    min_ram=8,
                )
            ],
            adapters={"matpool": mp},
        )
        job = jobs[0]
        self.assertEqual(job.kinds, ("machine",))
        self.assertEqual(job.gpu_patterns, ("4090",))
        self.assertEqual(
            job.reset_prefixes,
            ("matpool|machine|13区|NVIDIA GeForce RTX 4090|",),
        )
        job.fetch_offers("machine")
        call = mp.calls[0][1]
        self.assertEqual(call["gpu_model"], "4090")
        self.assertEqual(call["region"], "13区")
        self.assertEqual(call["min_free"], 1)
        self.assertEqual(call["max_price"], 3)
        self.assertEqual(call["min_vram_gb"], 24)
        self.assertEqual(call["min_ram_gb"], 8)

    def test_matpool_prefix_no_filter(self):
        mp = FakeMatpool()
        jobs, _ = self.make_jobs(
            [target("matpool", "matpool")],
            adapters={"matpool": mp},
        )
        self.assertEqual(
            jobs[0].reset_prefixes, ("matpool|machine|",)
        )
        self.assertEqual(mp.model_calls, 0)
        self.assertEqual(mp.region_calls, 0)

    def test_matpool_prefix_region_only(self):
        mp = FakeMatpool()
        jobs, _ = self.make_jobs(
            [target("matpool", "matpool", region="13区")],
            adapters={"matpool": mp},
        )
        self.assertEqual(
            jobs[0].reset_prefixes, ("matpool|machine|13区|",)
        )
        self.assertEqual(mp.model_calls, 0)
        self.assertEqual(mp.region_calls, 1)

    def test_matpool_prefix_gpu_only(self):
        mp = FakeMatpool()
        jobs, _ = self.make_jobs(
            [target("matpool", "matpool", gpu="4090")],
            adapters={"matpool": mp},
        )
        self.assertEqual(
            jobs[0].reset_prefixes,
            ("matpool|machine|13区|NVIDIA GeForce RTX 4090|",),
        )
        self.assertEqual(mp.model_calls, 1)
        self.assertEqual(mp.region_calls, 1)

    def test_matpool_unknown_model_or_region_yields_broken_job(self):
        for options in ({"gpu": "不存在"}, {"region": "不存在"}):
            with self.subTest(options=options):
                jobs, _ = self.make_jobs(
                    [target("matpool", "matpool", **options)],
                    adapters={"matpool": FakeMatpool()},
                )
                self.assertIsInstance(jobs[0], BrokenWatchJob)
                self.assertIsInstance(jobs[0].error, AdapterError)
                with self.assertRaises(AdapterError):
                    jobs[0].fetch_offers("machine")

    def test_builds_gpugeek_job(self):
        gg = FakeGPUGeek()
        jobs, _ = self.make_jobs(
            [
                target(
                    "gpugeek-a100",
                    "gpugeek",
                    gpu="A100",
                    region="西北一区",
                    max_price=7,
                    min_vram=40,
                    min_ram=8,
                )
            ],
            adapters={"gpugeek": gg},
        )
        job = jobs[0]
        self.assertEqual(job.kinds, ("cloud",))
        self.assertEqual(job.gpu_patterns, ("A100",))
        self.assertEqual(
            job.reset_prefixes,
            ("gpugeek|cloud|西北一区|A100-SXM4-80G|",),
        )
        self.assertEqual(len(gg.scan_calls), 1)
        job.fetch_offers("cloud")
        call = gg.calls[0][1]
        self.assertEqual(call["gpu_model"], "A100")
        self.assertEqual(call["region"], "西北一区")
        self.assertEqual(call["min_free"], 1)
        self.assertEqual(call["max_price"], 7)
        self.assertEqual(call["min_vram_gb"], 40)
        self.assertEqual(call["min_ram_gb"], 8)

    def test_gpugeek_prefix_no_filter(self):
        gg = FakeGPUGeek()
        jobs, _ = self.make_jobs(
            [target("gpugeek", "gpugeek")],
            adapters={"gpugeek": gg},
        )
        self.assertEqual(
            jobs[0].reset_prefixes, ("gpugeek|cloud|",)
        )
        self.assertEqual(gg.scan_calls, [])
        self.assertEqual(gg.model_calls, 0)
        self.assertEqual(gg.region_calls, 0)

    def test_gpugeek_prefix_region_only(self):
        gg = FakeGPUGeek()
        jobs, _ = self.make_jobs(
            [target("gpugeek", "gpugeek", region="西北一区")],
            adapters={"gpugeek": gg},
        )
        self.assertEqual(
            jobs[0].reset_prefixes,
            ("gpugeek|cloud|西北一区|",),
        )
        self.assertEqual(len(gg.scan_calls), 1)
        self.assertEqual(gg.model_calls, 0)
        self.assertEqual(gg.region_calls, 0)

    def test_gpugeek_prefix_gpu_only(self):
        gg = FakeGPUGeek()
        jobs, _ = self.make_jobs(
            [target("gpugeek", "gpugeek", gpu="A100")],
            adapters={"gpugeek": gg},
        )
        self.assertEqual(
            jobs[0].reset_prefixes,
            ("gpugeek|cloud|西北一区|A100-SXM4-80G|",),
        )
        self.assertEqual(len(gg.scan_calls), 1)
        self.assertEqual(gg.model_calls, 0)
        self.assertEqual(gg.region_calls, 0)

    def test_gpugeek_prefix_region_aliases(self):
        for alias in ("西北地区", "qingyang-a"):
            with self.subTest(alias=alias):
                gg = FakeGPUGeek()
                jobs, _ = self.make_jobs(
                    [target("gpugeek", "gpugeek", region=alias)],
                    adapters={"gpugeek": gg},
                )
                self.assertEqual(
                    jobs[0].reset_prefixes,
                    ("gpugeek|cloud|西北一区|",),
                )

    def test_gpugeek_prefix_gpu_and_region_alias(self):
        gg = FakeGPUGeek()
        jobs, _ = self.make_jobs(
            [
                target(
                    "gpugeek",
                    "gpugeek",
                    gpu="A100",
                    region="qingyang-a",
                )
            ],
            adapters={"gpugeek": gg},
        )
        self.assertEqual(
            jobs[0].reset_prefixes,
            ("gpugeek|cloud|西北一区|A100-SXM4-80G|",),
        )

    def test_gpugeek_prefix_falls_back_to_catalog_without_offers(self):
        gg = FakeGPUGeek(offers=[])
        jobs, _ = self.make_jobs(
            [target("gpugeek", "gpugeek", region="西北一区")],
            adapters={"gpugeek": gg},
        )
        self.assertEqual(
            jobs[0].reset_prefixes,
            ("gpugeek|cloud|西北一区|",),
        )
        self.assertEqual(gg.region_calls, 1)

    def test_gpugeek_unknown_model_or_region_yields_broken_job(self):
        for options in ({"gpu": "不存在"}, {"region": "不存在"}):
            with self.subTest(options=options):
                jobs, _ = self.make_jobs(
                    [target("gpugeek", "gpugeek", **options)],
                    adapters={"gpugeek": FakeGPUGeek()},
                )
                self.assertIsInstance(jobs[0], BrokenWatchJob)
                self.assertIsInstance(jobs[0].error, AdapterError)
                with self.assertRaises(AdapterError):
                    jobs[0].fetch_offers("cloud")

    def test_gpushare_no_filter_skips_catalog_scans(self):
        gs = FakeGpuShare()
        jobs, _ = self.make_jobs(
            [target("g", "gpushare")],
            adapters={"gpushare": gs},
        )
        self.assertEqual(gs.model_calls, 0)
        self.assertEqual(gs.region_calls, 0)
        self.assertEqual(
            jobs[0].reset_prefixes, ("gpushare|machine|",)
        )


class MultiModelJobTests(unittest.TestCase):
    def test_gpushare_fans_out_over_models(self):
        class MultiGpuShare(FakeGpuShare):
            def list_models(self):
                return [
                    {"name": "4090", "count": 1, "min_price": 2.5},
                    {"name": "A100", "count": 1, "min_price": 5.0},
                ]

        adapter = MultiGpuShare()
        job = build_jobs(
            config([target("a", "gpushare", gpu=("4090", "A100"))]),
            adapters={"gpushare": adapter},
            notifier_builder=lambda names: RecordingNotifier(names),
        )[0]
        job.fetch_offers("machine")
        self.assertEqual(
            [call[1]["gpu_model"] for call in adapter.calls],
            ["4090", "A100"],
        )

    def test_gpugeek_both_queries_both_markets(self):
        adapter = FakeGPUGeek(offers=[])
        job = build_jobs(
            config([target("a", "gpugeek", kind="both", gpu=("A100",))]),
            adapters={"gpugeek": adapter},
            notifier_builder=lambda names: RecordingNotifier(names),
        )[0]
        self.assertEqual(set(job.kinds), {"cloud", "bms"})
        job.fetch_offers("cloud")
        job.fetch_offers("bms")
        self.assertTrue(any(c[0] == "offers" for c in adapter.calls))
        self.assertTrue(any(c[0] == "bms" for c in adapter.calls))

    def test_gpugeek_both_tolerates_model_missing_in_one_market(self):
        from dataclasses import replace

        cloud = gpugeek_offer()
        bms = replace(
            cloud,
            service_kind="bms",
            gpu_model="B200",
            price_per_hour=None,
            charge_type="monthly",
        )
        adapter = FakeGPUGeek(offers=[cloud])
        adapter.list_bms_offers = lambda **kwargs: [bms]
        job = build_jobs(
            config([target(
                "a", "gpugeek", kind="both",
                gpu=("A100-SXM4-80G",),
            )]),
            adapters={"gpugeek": adapter},
            notifier_builder=lambda names: RecordingNotifier(names),
        )[0]
        self.assertNotIsInstance(job, BrokenWatchJob)
        self.assertIn(
            "gpugeek|cloud|西北一区|A100-SXM4-80G|",
            job.reset_prefixes,
        )
        self.assertIn("gpugeek|bms|", job.reset_prefixes)

    def test_gpugeek_bms_prefix(self):
        adapter = FakeGPUGeek(offers=[])
        job = build_jobs(
            config([target("a", "gpugeek", kind="bms", gpu=("A100",))]),
            adapters={"gpugeek": adapter},
            notifier_builder=lambda names: RecordingNotifier(names),
        )[0]
        self.assertTrue(
            any(p.startswith("gpugeek|bms|") for p in job.reset_prefixes)
        )
