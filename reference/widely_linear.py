"""Pure-Python reference for the widely-linear complex transformation.

This file is intentionally small and dependency-free. It models the algebra
behind the CUDA project without reproducing any private kernel source.
"""

from __future__ import annotations

from math import copysign
from random import Random
from typing import Iterable

Matrix = list[list[float]]
Vector = list[float]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    assert a and b and len(a[0]) == len(b)
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def matvec(a: Matrix, x: Vector) -> Vector:
    assert a and len(a[0]) == len(x)
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def add(a: Matrix, b: Matrix) -> Matrix:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def sub(a: Matrix, b: Matrix) -> Matrix:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def scale(a: Matrix, factor: float) -> Matrix:
    return [[factor * value for value in row] for row in a]


def split_blocks(a: Matrix) -> tuple[Matrix, Matrix, Matrix, Matrix]:
    rows = len(a)
    cols = len(a[0])
    if rows % 2 or cols % 2:
        raise ValueError(f"matrix dimensions must be even, got {rows}x{cols}")
    half_r = rows // 2
    half_c = cols // 2
    a11 = [row[:half_c] for row in a[:half_r]]
    a12 = [row[half_c:] for row in a[:half_r]]
    a21 = [row[:half_c] for row in a[half_r:]]
    a22 = [row[half_c:] for row in a[half_r:]]
    return a11, a12, a21, a22


def widely_linear_from_real(a: Matrix) -> dict[str, Matrix]:
    """Convert a real block matrix into U and W branches."""
    a11, a12, a21, a22 = split_blocks(a)
    return {
        "u_real": scale(add(a11, a22), 0.5),
        "u_imag": scale(sub(a21, a12), 0.5),
        "w_real": scale(sub(a11, a22), 0.5),
        "w_imag": scale(add(a12, a21), 0.5),
    }


def reconstruct_real_matrix(
    u_real: Matrix,
    u_imag: Matrix,
    w_real: Matrix,
    w_imag: Matrix,
) -> Matrix:
    """Inverse of ``widely_linear_from_real`` before quantization."""
    a11 = add(w_real, u_real)
    a12 = sub(w_imag, u_imag)
    a21 = add(w_imag, u_imag)
    a22 = sub(u_real, w_real)
    return [left + right for left, right in zip(a11, a12)] + [
        left + right for left, right in zip(a21, a22)
    ]


def apply_widely_linear(
    u_real: Matrix,
    u_imag: Matrix,
    w_real: Matrix,
    w_imag: Matrix,
    x_real: Vector,
    x_imag: Vector,
) -> tuple[Vector, Vector]:
    """Evaluate y = U*x + W*conj(x) using only real arithmetic."""
    ux_r = matvec(u_real, x_real)
    uy_r = matvec(u_imag, x_real)
    ux_i = matvec(u_real, x_imag)
    uy_i = matvec(u_imag, x_imag)
    wx_r = matvec(w_real, x_real)
    wy_r = matvec(w_imag, x_real)
    wx_i = matvec(w_real, x_imag)
    wy_i = matvec(w_imag, x_imag)
    y_real = [
        ux_r[i] - uy_i[i] + wx_r[i] + wy_i[i]
        for i in range(len(x_real))
    ]
    y_imag = [
        uy_r[i] + ux_i[i] + wy_r[i] - wx_i[i]
        for i in range(len(x_real))
    ]
    return y_real, y_imag


def phase_quantize_v1(
    w_real: Matrix,
    w_imag: Matrix,
) -> tuple[Matrix, Matrix, float, float]:
    """Quantize one complex matrix to {+-scale, +-i*scale}.

    The nearest axis is selected using the same dominant-axis rule as the
    phase codebook. A two-stage caller recursively quantizes the residual.
    """
    rows = len(w_real)
    cols = len(w_real[0])
    real_positions: list[tuple[int, int]] = []
    imag_positions: list[tuple[int, int]] = []
    for i in range(rows):
        for j in range(cols):
            ar = abs(w_real[i][j])
            ai = abs(w_imag[i][j])
            if ar > ai:
                real_positions.append((i, j))
            elif ai > ar:
                imag_positions.append((i, j))
            elif ar == 0.0:
                real_positions.append((i, j))
            elif w_real[i][j] * w_imag[i][j] >= 0.0:
                imag_positions.append((i, j))
            else:
                real_positions.append((i, j))

    real_scale = (
        sum(abs(w_real[i][j]) for i, j in real_positions) / len(real_positions)
        if real_positions
        else 0.0
    )
    imag_scale = (
        sum(abs(w_imag[i][j]) for i, j in imag_positions) / len(imag_positions)
        if imag_positions
        else 0.0
    )
    real_scale = max(real_scale, 1e-6) if real_positions else 0.0
    imag_scale = max(imag_scale, 1e-6) if imag_positions else 0.0

    q_real = [[0.0 for _ in range(cols)] for _ in range(rows)]
    q_imag = [[0.0 for _ in range(cols)] for _ in range(rows)]
    for i, j in real_positions:
        q_real[i][j] = copysign(real_scale, w_real[i][j] if w_real[i][j] != 0 else 1.0)
    for i, j in imag_positions:
        q_imag[i][j] = copysign(imag_scale, w_imag[i][j] if w_imag[i][j] != 0 else 1.0)
    return q_real, q_imag, real_scale, imag_scale


def quantize_two_stage(
    w_real: Matrix,
    w_imag: Matrix,
) -> tuple[tuple[Matrix, Matrix, float, float], tuple[Matrix, Matrix, float, float]]:
    """Two-stage residual quantization used by the Fairy2i-W2 style model."""
    stage0 = phase_quantize_v1(w_real, w_imag)
    residual_real = sub(w_real, stage0[0])
    residual_imag = sub(w_imag, stage0[1])
    stage1 = phase_quantize_v1(residual_real, residual_imag)
    return stage0, stage1


def dequantize_two_stage(
    stage0: tuple[Matrix, Matrix, float, float],
    stage1: tuple[Matrix, Matrix, float, float],
) -> tuple[Matrix, Matrix]:
    real = add(stage0[0], stage1[0])
    imag = add(stage0[1], stage1[1])
    return real, imag


def max_abs_diff(a: Matrix, b: Matrix) -> float:
    return max(
        abs(a[i][j] - b[i][j])
        for i in range(len(a))
        for j in range(len(a[0]))
    )


def _dot(a: Iterable[float], b: Iterable[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def demo() -> None:
    rng = Random(7)
    real = [[rng.uniform(-1.0, 1.0) for _ in range(4)] for _ in range(4)]
    imag = [[rng.uniform(-1.0, 1.0) for _ in range(4)] for _ in range(4)]
    branch = widely_linear_from_real(real)
    x = [rng.uniform(-1.0, 1.0) for _ in range(4)]
    y_expected = matvec(real, x)
    y_real, y_imag = apply_widely_linear(
        branch["u_real"],
        branch["u_imag"],
        branch["w_real"],
        branch["w_imag"],
        x[:2],
        x[2:],
    )
    error = max(abs(a - b) for a, b in zip(y_expected, y_real + y_imag))
    print(f"exact widely-linear error: {error:.3e}")
    stage0, stage1 = quantize_two_stage(imag, imag)
    approx_real, approx_imag = dequantize_two_stage(stage0, stage1)
    print(f"two-stage residual max diff: {max_abs_diff(imag, approx_real):.3f}")


if __name__ == "__main__":
    demo()
