import unittest

from cloudgpu.timefmt import format_cst


class TimeFormatTests(unittest.TestCase):
    def test_utc_to_cst(self):
        self.assertEqual(
            format_cst("2026-12-05T17:12:44Z"),
            "2026-12-06 01:12:44 CST",
        )

    def test_offset_to_cst(self):
        self.assertEqual(
            format_cst("2026-12-05T17:12:44+00:00"),
            "2026-12-06 01:12:44 CST",
        )

    def test_date_only_unchanged(self):
        self.assertEqual(format_cst("2027-07-01"), "2027-07-01")

    def test_invalid_and_empty(self):
        self.assertEqual(format_cst(None), "-")
        self.assertEqual(format_cst(""), "-")
        self.assertEqual(format_cst("not-a-time"), "not-a-time")
