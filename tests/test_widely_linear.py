import unittest
from random import Random

from reference.widely_linear import (
    apply_widely_linear,
    dequantize_two_stage,
    matvec,
    max_abs_diff,
    phase_quantize_v1,
    quantize_two_stage,
    reconstruct_real_matrix,
    widely_linear_from_real,
)


class WidelyLinearReferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = Random(11)
        self.matrix = [[rng.uniform(-1.0, 1.0) for _ in range(4)] for _ in range(4)]
        self.vector = [rng.uniform(-1.0, 1.0) for _ in range(4)]

    def test_block_transform_is_exact(self) -> None:
        branch = widely_linear_from_real(self.matrix)
        rebuilt = reconstruct_real_matrix(
            branch["u_real"],
            branch["u_imag"],
            branch["w_real"],
            branch["w_imag"],
        )
        self.assertLess(max_abs_diff(self.matrix, rebuilt), 1e-12)

    def test_widely_linear_matches_real_linear(self) -> None:
        branch = widely_linear_from_real(self.matrix)
        expected = matvec(self.matrix, self.vector)
        y_real, y_imag = apply_widely_linear(
            branch["u_real"],
            branch["u_imag"],
            branch["w_real"],
            branch["w_imag"],
            self.vector[:2],
            self.vector[2:],
        )
        actual = y_real + y_imag
        self.assertLess(
            max(abs(a - b) for a, b in zip(expected, actual)),
            1e-12,
        )

    def test_phase_quantization_marks_each_entry_as_one_axis(self) -> None:
        real = [[1.0, 0.1], [-0.5, 0.2]]
        imag = [[0.2, -0.8], [0.1, 0.7]]
        q_real, q_imag, _, _ = phase_quantize_v1(real, imag)
        for i in range(2):
            for j in range(2):
                self.assertTrue(q_real[i][j] == 0.0 or q_imag[i][j] == 0.0)

    def test_two_stage_dequantization_is_close_to_target(self) -> None:
        real = [[0.9, -0.3, 0.2, 0.0], [0.1, 0.7, -0.4, 0.2]]
        imag = [[0.2, 0.6, -0.1, 0.3], [-0.7, 0.1, 0.5, -0.2]]
        stage0, stage1 = quantize_two_stage(real, imag)
        approx_real, approx_imag = dequantize_two_stage(stage0, stage1)
        self.assertLess(max_abs_diff(real, approx_real), 0.75)
        self.assertLess(max_abs_diff(imag, approx_imag), 0.75)


if __name__ == "__main__":
    unittest.main()
