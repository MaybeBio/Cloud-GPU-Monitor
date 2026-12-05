import unittest

from cloudgpu.models import AdapterCapabilities, GpuOffer, filter_offers


def offer(
    gpu_model, free, display_name=None, extra=None, machine_id=None
):
    return GpuOffer(
        platform="mornai",
        service_kind="cloud",
        gpu_model=gpu_model,
        display_name=display_name or gpu_model,
        description="",
        gpu_memory_gb=24,
        free=free,
        machine_id=machine_id,
        checked_at="2026-12-03T00:00:00Z",
        extra=extra,
    )


class GpuOfferTests(unittest.TestCase):
    def test_available_and_to_dict(self):
        item = offer("RTX4090", 2)
        self.assertTrue(item.available)
        data = item.to_dict()
        self.assertEqual(data["gpu_model"], "RTX4090")
        self.assertEqual(data["free"], 2)
        self.assertIsNone(data["total"])

    def test_extra_is_preserved_in_dict(self):
        item = offer("RTX4090", 2, extra={"machine_tag": "A区", "price": 1.5})
        self.assertEqual(
            item.to_dict()["extra"],
            {"machine_tag": "A区", "price": 1.5},
        )

    def test_capabilities_default_to_read_only_platform_total(self):
        caps = AdapterCapabilities()
        self.assertTrue(caps.read_only)
        self.assertFalse(caps.purchase)
        self.assertFalse(caps.instances)
        self.assertFalse(caps.stop)
        self.assertFalse(caps.ttl)
        self.assertFalse(caps.machine_level)
        self.assertFalse(caps.region)
        self.assertFalse(caps.price)
        self.assertFalse(caps.total)

    def test_capabilities_accepts_write_flags(self):
        caps = AdapterCapabilities(
            read_only=False,
            purchase=True,
            instances=True,
            stop=True,
            ttl=True,
        )
        self.assertFalse(caps.read_only)
        self.assertTrue(caps.purchase)
        self.assertTrue(caps.instances)
        self.assertTrue(caps.stop)
        self.assertTrue(caps.ttl)


class FilterOffersTests(unittest.TestCase):
    def test_4090_matches_both_memory_variants_case_insensitively(self):
        offers = [offer("RTX4090_48", 1), offer("RTX4090", 0), offer("A100_40", 1)]
        result = filter_offers(offers, gpu_patterns=["4090"], min_free=0)
        self.assertEqual([o.gpu_model for o in result], ["RTX4090_48", "RTX4090"])

    def test_min_free_excludes_zero(self):
        offers = [offer("RTX4090", 1), offer("RTX3080", 0)]
        result = filter_offers(offers, min_free=1)
        self.assertEqual([o.gpu_model for o in result], ["RTX4090"])

    def test_no_pattern_returns_all_at_or_above_min(self):
        offers = [offer("RTX4090", 1), offer("RTX3080", 0)]
        self.assertEqual(len(filter_offers(offers, min_free=0)), 2)
        self.assertEqual(len(filter_offers(offers, min_free=1)), 1)

    def test_filter_by_machine_ids(self):
        offers = [
            offer("X", 1, machine_id="m-1"),
            offer("X", 1, machine_id="m-2"),
        ]
        result = filter_offers(offers, machine_ids=("m-2",))
        self.assertEqual([o.machine_id for o in result], ["m-2"])

    def test_machine_ids_use_exact_match(self):
        offers = [
            offer("X", 1, machine_id="m-1"),
            offer("X", 1, machine_id="m-12"),
        ]
        result = filter_offers(offers, machine_ids=("m-1",))
        self.assertEqual([o.machine_id for o in result], ["m-1"])

    def test_machine_ids_exclude_offers_without_machine_id(self):
        offers = [
            offer("X", 1),
            offer("X", 1, machine_id="m-1"),
        ]
        result = filter_offers(offers, machine_ids=("m-1",))
        self.assertEqual([o.machine_id for o in result], ["m-1"])

    def test_empty_machine_ids_keeps_all(self):
        offers = [
            offer("X", 1),
            offer("X", 1, machine_id="m-1"),
        ]
        self.assertEqual(len(filter_offers(offers, machine_ids=())), 2)
