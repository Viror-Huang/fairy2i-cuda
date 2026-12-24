import unittest
from pathlib import Path

from scripts.evidence_report import build_report, format_markdown


RESULTS = Path(__file__).resolve().parents[1] / "cuda-lab" / "results"
HISTORY = Path(__file__).resolve().parents[1] / "benchmarks" / "reference-raw-lines.md"


class EvidenceReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = build_report(RESULTS, HISTORY)

    def test_historical_reference_rows_are_present(self) -> None:
        rows = self.report["historical"]
        rtx_pp = next(
            row for row in rows
            if row["label"].startswith("RTX 4090") and row["test"] == "pp512"
        )
        rtx_tg = next(
            row for row in rows
            if row["label"].startswith("RTX 4090") and row["test"] == "tg256"
        )
        self.assertEqual(rtx_pp["mean"], 1937.86)
        self.assertEqual(rtx_pp["std"], 26.12)
        self.assertEqual(rtx_tg["mean"], 79.17)
        self.assertEqual(rtx_tg["std"], 0.11)

    def test_operator_best_variants_match_logged_speedups(self) -> None:
        expected = {
            "1024x1024": ("warp_row2_ilp4x4", 9.91),
            "4096x4096": ("warp_row2_ilp4x4_sk2", 5.53),
            "11008x4096": ("warp_row2_ilp4x4", 2.35),
            "16384x4096": ("warp_row2_ilp4x4_sk4", 1.66),
        }
        for shape, (variant, speedup) in expected.items():
            row = self.report["operator"][shape]
            self.assertEqual(row["best_variant"], variant)
            self.assertAlmostEqual(row["best_speedup"], speedup, places=2)

    def test_runtime_graph_evidence_is_present(self) -> None:
        runtime = self.report["runtime"]
        self.assertAlmostEqual(runtime["small8"]["event_speedup"], 1.111, places=3)
        self.assertAlmostEqual(runtime["square4"]["event_speedup"], 1.019, places=3)
        self.assertEqual(runtime["small8"]["max_abs"], 0.0)
        self.assertEqual(runtime["square4"]["max_abs"], 0.0)

    def test_scheduler_evidence_is_present(self) -> None:
        scheduler = self.report["scheduler"]
        self.assertAlmostEqual(scheduler["compute"][8]["speedup"], 1.697, places=3)
        self.assertAlmostEqual(scheduler["pinned_io"][8]["speedup"], 2.028, places=3)
        self.assertAlmostEqual(scheduler["burst"][8]["speedup"], 2.115, places=3)
        self.assertEqual(scheduler["open_loop_concurrency"][1]["max_queue"], 64)
        self.assertEqual(scheduler["open_loop_concurrency"][2]["max_queue"], 2)
        self.assertEqual(scheduler["open_loop_concurrency"][8]["worst_error"], 0)

    def test_nsight_systems_counts_are_parsed(self) -> None:
        nsys = self.report["nsys"]
        self.assertEqual(nsys["small8"]["api_calls"]["cudaLaunchKernel"], 8)
        self.assertEqual(nsys["small8"]["api_calls"]["graph_launch"], 1)
        self.assertEqual(nsys["small8"]["kernel_instances"]["gemv"], 16)
        self.assertEqual(nsys["square4"]["kernel_instances"]["gemv"], 8)
        self.assertEqual(nsys["square4"]["kernel_instances"]["reduce"], 8)

    def test_markdown_contains_key_rows(self) -> None:
        markdown = format_markdown(self.report)
        self.assertIn("warp_row2_ilp4x4_sk2", markdown)
        self.assertIn("small8", markdown)
        self.assertIn("Nsight Systems", markdown)
        self.assertIn("30", markdown)


if __name__ == "__main__":
    unittest.main()
