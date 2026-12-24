import unittest

from scripts.summarize_bench import format_markdown, parse_lines, parse_speed


class SummarizeBenchTest(unittest.TestCase):
    def test_parses_rtx_4090_rows(self) -> None:
        lines = [
            "| model | size | params | backend | ngl | test | t/s |",
            "| --- | ---: | ---: | --- | --: | --- | ---: |",
            "| fairy2i 32B BF16 | 16.42 GiB | 16.83 B | CUDA | 999 | pp512 | 1937.86 ± 26.12 |",
            "| fairy2i 32B BF16 | 16.42 GiB | 16.83 B | CUDA | 999 | tg256 | 79.17 +/- 0.11 |",
        ]
        rows = parse_lines(lines, "historical.log")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].test, "pp512")
        self.assertEqual(rows[0].mean, 1937.86)
        self.assertEqual(rows[0].std, 26.12)
        self.assertEqual(rows[1].test, "tg256")
        self.assertEqual(rows[1].mean, 79.17)

    def test_ignores_malformed_rows(self) -> None:
        lines = [
            "not a row",
            "| a | b | c |",
            "| m | s | p | CUDA | 999 | pp512 | n/a |",
        ]
        self.assertEqual(parse_lines(lines, "bad.log"), [])

    def test_speed_parser_accepts_ascii_and_unicode_separators(self) -> None:
        self.assertEqual(parse_speed("1937.86 +/- 26.12"), (1937.86, 26.12))
        self.assertEqual(parse_speed("79.17 ± 0.11"), (79.17, 0.11))
        self.assertIsNone(parse_speed("not-a-number"))

    def test_markdown_output_contains_columns(self) -> None:
        rows = parse_lines(
            ["| m | 1 GiB | 1 B | CUDA | 999 | pp512 | 10.50 ± 0.25 |"],
            "sample.log",
        )
        markdown = format_markdown(rows)
        self.assertIn("| source | model | backend | ngl | test |", markdown)
        self.assertIn("10.50", markdown)


if __name__ == "__main__":
    unittest.main()
