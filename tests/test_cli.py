import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cloudgpu.cli import main
from cloudgpu.errors import AdapterError
from cloudgpu.models import GpuOffer


def offer(model, free, kind="cloud"):
    return GpuOffer(
        platform="mornai",
        service_kind=kind,
        gpu_model=model,
        display_name=model,
        description="",
        gpu_memory_gb=24,
        free=free,
        url="https://www.mornai.cn/store/list",
        checked_at="2026-12-03T12:00:00Z",
    )


class FakeAdapter:
    platform = "mornai"
    KINDS = ("cloud", "container")

    def __init__(self, offers_by_kind=None, error=None):
        self.offers_by_kind = offers_by_kind or {}
        self.error = error
        self.calls = []

    def list_offers(self, *, kind="cloud"):
        self.calls.append(kind)
        if self.error:
            raise self.error
        return self.offers_by_kind.get(kind, [])


def run(argv, adapter):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, adapter=adapter)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_json_contract_and_filters(self):
        adapter = FakeAdapter(
            {"cloud": [offer("RTX4090_48", 1), offer("RTX4090", 0)]}
        )
        code, out, _ = run(["mornai", "--gpu", "4090", "--json"], adapter)
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["platform"], "mornai")
        self.assertEqual(payload["kind"], "cloud")
        self.assertEqual(
            [o["gpu_model"] for o in payload["offers"]], ["RTX4090_48"]
        )
        self.assertIn("extra", payload["offers"][0])

    def test_all_includes_zero_free(self):
        adapter = FakeAdapter(
            {"cloud": [offer("RTX4090_48", 1), offer("RTX4090", 0)]}
        )
        code, out, _ = run(["mornai", "--all", "--json"], adapter)
        self.assertEqual(code, 0)
        self.assertEqual(len(json.loads(out)["offers"]), 2)

    def test_kind_both_merges_without_dedup(self):
        adapter = FakeAdapter(
            {
                "cloud": [offer("RTX4090_48", 1, "cloud")],
                "container": [offer("RTX4090_48", 1, "container")],
            }
        )
        code, out, _ = run(["mornai", "--kind", "both", "--json"], adapter)
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["kind"], "both")
        self.assertEqual(
            [o["service_kind"] for o in payload["offers"]],
            ["cloud", "container"],
        )
        self.assertEqual(adapter.calls, ["cloud", "container"])

    def test_no_results_is_success(self):
        code, out, _ = run(
            ["mornai", "--gpu", "none", "--json"], FakeAdapter({"cloud": []})
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["offers"], [])

    def test_adapter_error_exits_3_with_json_error(self):
        code, out, err = run(
            ["mornai", "--json"], FakeAdapter(error=AdapterError("boom"))
        )
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(out), {"error": "boom"})
        self.assertIn("boom", err)

    def test_text_output_mentions_platform_limit(self):
        adapter = FakeAdapter({"cloud": [offer("RTX4090_48", 1)]})
        code, out, _ = run(["mornai"], adapter)
        self.assertEqual(code, 0)
        self.assertIn("RTX4090_48", out)
        self.assertIn("全平台", out)
