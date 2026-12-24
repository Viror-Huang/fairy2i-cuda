import unittest

from scripts.paired_env_sweep import CLEAR_ENV, parse_speed


class PairedEnvSweepTest(unittest.TestCase):
    def test_parses_last_fairy2i_row_from_unicode_table(self) -> None:
        output = "\n".join(
            [
                "| model | size | params | backend | ngl | test | t/s |",
                "| --- | ---: | ---: | --- | --: | --- | ---: |",
                "| fairy2i 7B Q4 | 3.38 GiB | 7.6 B | CUDA | 999 | pp512 | 111.10 ± 1.00 |",
                "| fairy2i 7B Q4 | 3.38 GiB | 7.6 B | CUDA | 999 | pp512 | 3286.31 ± 2.36 |",
            ]
        )
        self.assertEqual(parse_speed(output), 3286.31)

    def test_rejects_output_without_fairy2i_speed_row(self) -> None:
        with self.assertRaises(ValueError):
            parse_speed("| other | 1 GiB | 1 B | CUDA | 999 | pp512 | 10.0 ± 0.1 |")

    def test_environment_clear_list_is_unique(self) -> None:
        self.assertEqual(len(CLEAR_ENV), len(set(CLEAR_ENV)))


if __name__ == "__main__":
    unittest.main()
