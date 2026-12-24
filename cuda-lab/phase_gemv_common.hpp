#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace phase_lab {

constexpr int kTile = 64;
constexpr int kCodesPerWord = 16;
constexpr int kStreams = 4;

// Stream order: U.stage0, U.stage1, W.stage0, W.stage1.
constexpr int kU0 = 0;
constexpr int kU1 = 1;
constexpr int kW0 = 2;
constexpr int kW1 = 3;

struct alignas(8) Complex {
    float re;
    float im;
};

struct PackedLayer {
    int m = 0;
    int k = 0;
    int words_per_row = 0;
    int m_tiles = 0;
    int k_tiles = 0;
    std::array<std::vector<uint32_t>, kStreams> codes;
    std::array<std::vector<Complex>, kStreams> scales;
};

struct QuantizationErrors {
    double stage0_mse;
    double stage1_mse;
};

inline uint32_t mix32(uint32_t value) {
    value += 0x9e3779b9u;
    value = (value ^ (value >> 16)) * 0x85ebca6bu;
    value = (value ^ (value >> 13)) * 0xc2b2ae35u;
    return value ^ (value >> 16);
}

inline float uniform_signed(uint32_t key) {
    const float unit = static_cast<float>(mix32(key) >> 8) * (1.0f / 16777216.0f);
    return unit * 2.0f - 1.0f;
}

inline Complex synthetic_value(int matrix_id, int row, int col, uint32_t seed) {
    const uint32_t index =
        seed +
        static_cast<uint32_t>(matrix_id) * 0x243f6a88u +
        static_cast<uint32_t>(row) * 0x85ebca6bu +
        static_cast<uint32_t>(col) * 0xc2b2ae35u;
    return Complex{
        uniform_signed(index ^ 0x68e31da4u),
        uniform_signed(index ^ 0xb5297a4du),
    };
}

inline Complex synthetic_input(int index, uint32_t seed) {
    const uint32_t key =
        seed ^ 0x1b56c4e9u ^
        (static_cast<uint32_t>(index) * 0x9e3779b9u);
    return Complex{
        uniform_signed(key ^ 0x3c6ef372u),
        uniform_signed(key ^ 0xa54ff53au),
    };
}

inline bool uses_real_axis(float real, float imag) {
    const float ar = std::fabs(real);
    const float ai = std::fabs(imag);
    if (ar > ai) {
        return true;
    }
    if (ai > ar) {
        return false;
    }
    if (ar == 0.0f) {
        return true;
    }
    return real * imag < 0.0f;
}

inline void phase_quantize_tile(
    const std::vector<Complex> & source,
    std::vector<Complex> * residual,
    std::vector<uint8_t> & codes,
    Complex & scale) {
    double real_sum = 0.0;
    double imag_sum = 0.0;
    int real_count = 0;
    int imag_count = 0;

    for (const Complex & value : source) {
        if (uses_real_axis(value.re, value.im)) {
            real_sum += std::fabs(value.re);
            ++real_count;
        } else {
            imag_sum += std::fabs(value.im);
            ++imag_count;
        }
    }

    const float real_scale = real_count > 0
        ? std::max(static_cast<float>(real_sum / real_count), 1.0e-6f)
        : 0.0f;
    const float imag_scale = imag_count > 0
        ? std::max(static_cast<float>(imag_sum / imag_count), 1.0e-6f)
        : 0.0f;
    scale = Complex{real_scale, imag_scale};

    for (size_t i = 0; i < source.size(); ++i) {
        const Complex value = source[i];
        const bool real_axis = uses_real_axis(value.re, value.im);
        float quantized_re = 0.0f;
        float quantized_im = 0.0f;
        uint8_t code = 0;
        if (real_axis) {
            const bool positive = value.re >= 0.0f;
            code = positive ? 1u : 0u;
            quantized_re = positive ? real_scale : -real_scale;
        } else {
            const bool positive = value.im >= 0.0f;
            code = positive ? 3u : 2u;
            quantized_im = positive ? imag_scale : -imag_scale;
        }
        codes[i] = code;
        if (residual != nullptr) {
            (*residual)[i] = Complex{
                value.re - quantized_re,
                value.im - quantized_im,
            };
        }
    }
}

inline void store_tile_codes(
    PackedLayer & layer,
    int stream,
    int tile_row,
    int tile_col,
    const std::vector<uint8_t> & tile_codes) {
    for (int local_row = 0; local_row < kTile; ++local_row) {
        const int row = tile_row * kTile + local_row;
        size_t row_base = static_cast<size_t>(row) * layer.words_per_row;
        for (int local_col = 0; local_col < kTile; ++local_col) {
            const int col = tile_col * kTile + local_col;
            const int word = col / kCodesPerWord;
            const int shift = 2 * (col % kCodesPerWord);
            layer.codes[stream][row_base + word] |=
                static_cast<uint32_t>(tile_codes[local_row * kTile + local_col]) << shift;
        }
    }
}

inline PackedLayer build_synthetic_layer(int m, int k, uint32_t seed) {
    if (m <= 0 || k <= 0 || m % kTile != 0 || k % kTile != 0) {
        throw std::invalid_argument("m and k must be positive multiples of 64");
    }

    PackedLayer layer;
    layer.m = m;
    layer.k = k;
    layer.words_per_row = k / kCodesPerWord;
    layer.m_tiles = m / kTile;
    layer.k_tiles = k / kTile;

    const size_t words = static_cast<size_t>(m) * layer.words_per_row;
    for (int stream = 0; stream < kStreams; ++stream) {
        layer.codes[stream].assign(words, 0u);
        layer.scales[stream].resize(static_cast<size_t>(layer.m_tiles) * layer.k_tiles);
    }

    std::vector<Complex> source(kTile * kTile);
    std::vector<Complex> residual(kTile * kTile);
    std::vector<uint8_t> stage0_codes(kTile * kTile);
    std::vector<uint8_t> stage1_codes(kTile * kTile);

    for (int matrix_id = 0; matrix_id < 2; ++matrix_id) {
        const int stage0_stream = matrix_id == 0 ? kU0 : kW0;
        const int stage1_stream = matrix_id == 0 ? kU1 : kW1;
        for (int tr = 0; tr < layer.m_tiles; ++tr) {
            for (int tc = 0; tc < layer.k_tiles; ++tc) {
                for (int local_row = 0; local_row < kTile; ++local_row) {
                    const int row = tr * kTile + local_row;
                    for (int local_col = 0; local_col < kTile; ++local_col) {
                        const int col = tc * kTile + local_col;
                        source[local_row * kTile + local_col] =
                            synthetic_value(matrix_id, row, col, seed);
                    }
                }

                const size_t tile_index =
                    static_cast<size_t>(tr) * layer.k_tiles + tc;
                phase_quantize_tile(
                    source,
                    &residual,
                    stage0_codes,
                    layer.scales[stage0_stream][tile_index]);
                store_tile_codes(
                    layer,
                    stage0_stream,
                    tr,
                    tc,
                    stage0_codes);

                phase_quantize_tile(
                    residual,
                    nullptr,
                    stage1_codes,
                    layer.scales[stage1_stream][tile_index]);
                store_tile_codes(
                    layer,
                    stage1_stream,
                    tr,
                    tc,
                    stage1_codes);
            }
        }
    }
    return layer;
}

inline std::vector<Complex> build_synthetic_input(int k, uint32_t seed) {
    std::vector<Complex> x(k);
    for (int i = 0; i < k; ++i) {
        x[i] = synthetic_input(i, seed);
    }
    return x;
}

inline Complex decode_phase(uint32_t code, const Complex & scale) {
    if (code < 2u) {
        return Complex{code == 1u ? scale.re : -scale.re, 0.0f};
    }
    return Complex{0.0f, code == 3u ? scale.im : -scale.im};
}

inline uint32_t code_at(
    const std::vector<uint32_t> & words,
    int words_per_row,
    int row,
    int col) {
    const size_t word = static_cast<size_t>(row) * words_per_row + col / kCodesPerWord;
    const int shift = 2 * (col % kCodesPerWord);
    return (words[word] >> shift) & 3u;
}

inline std::vector<Complex> cpu_gemv_direct(
    const PackedLayer & layer,
    const std::vector<Complex> & x) {
    if (static_cast<int>(x.size()) != layer.k) {
        throw std::invalid_argument("input length does not match K");
    }

    std::vector<Complex> y(layer.m, Complex{0.0f, 0.0f});
    for (int row = 0; row < layer.m; ++row) {
        double out_re = 0.0;
        double out_im = 0.0;
        for (int col = 0; col < layer.k; ++col) {
            const size_t tile =
                static_cast<size_t>(row / kTile) * layer.k_tiles + col / kTile;
            const Complex u0 = decode_phase(
                code_at(layer.codes[kU0], layer.words_per_row, row, col),
                layer.scales[kU0][tile]);
            const Complex u1 = decode_phase(
                code_at(layer.codes[kU1], layer.words_per_row, row, col),
                layer.scales[kU1][tile]);
            const Complex w0 = decode_phase(
                code_at(layer.codes[kW0], layer.words_per_row, row, col),
                layer.scales[kW0][tile]);
            const Complex w1 = decode_phase(
                code_at(layer.codes[kW1], layer.words_per_row, row, col),
                layer.scales[kW1][tile]);

            const double xr = x[col].re;
            const double xi = x[col].im;
            const double ur = static_cast<double>(u0.re) + u1.re;
            const double ui = static_cast<double>(u0.im) + u1.im;
            const double wr = static_cast<double>(w0.re) + w1.re;
            const double wi = static_cast<double>(w0.im) + w1.im;

            // U*x + W*conj(x)
            out_re += ur * xr - ui * xi + wr * xr + wi * xi;
            out_im += ui * xr + ur * xi + wi * xr - wr * xi;
        }
        y[row] = Complex{
            static_cast<float>(out_re),
            static_cast<float>(out_im),
        };
    }
    return y;
}

inline void accumulate_phase_cpu(
    bool is_w,
    uint32_t code,
    const Complex & scale,
    float xr,
    float xi,
    float & out_re,
    float & out_im) {
    const bool imag_axis = (code & 2u) != 0u;
    const float magnitude = imag_axis ? scale.im : scale.re;
    const float coefficient = (code & 1u) != 0u ? magnitude : -magnitude;
    const float effective_xi = is_w ? -xi : xi;
    const float real_term = imag_axis ? -effective_xi : xr;
    const float imag_term = imag_axis ? xr : effective_xi;
    out_re = std::fma(coefficient, real_term, out_re);
    out_im = std::fma(coefficient, imag_term, out_im);
}

inline std::vector<Complex> cpu_gemv_branchless(
    const PackedLayer & layer,
    const std::vector<Complex> & x) {
    std::vector<Complex> y(layer.m, Complex{0.0f, 0.0f});
    for (int row = 0; row < layer.m; ++row) {
        float out_re = 0.0f;
        float out_im = 0.0f;
        const size_t row_base = static_cast<size_t>(row) * layer.words_per_row;
        for (int word = 0; word < layer.words_per_row; ++word) {
            const size_t tile =
                static_cast<size_t>(row / kTile) * layer.k_tiles +
                (word * kCodesPerWord) / kTile;
            const uint32_t b0 = layer.codes[kU0][row_base + word];
            const uint32_t b1 = layer.codes[kU1][row_base + word];
            const uint32_t b2 = layer.codes[kW0][row_base + word];
            const uint32_t b3 = layer.codes[kW1][row_base + word];
            for (int j = 0; j < kCodesPerWord; ++j) {
                const int shift = 2 * j;
                const Complex xv = x[word * kCodesPerWord + j];
                const float xr = xv.re;
                const float xi = xv.im;
                accumulate_phase_cpu(
                    false, (b0 >> shift) & 3u, layer.scales[kU0][tile],
                    xr, xi, out_re, out_im);
                accumulate_phase_cpu(
                    false, (b1 >> shift) & 3u, layer.scales[kU1][tile],
                    xr, xi, out_re, out_im);
                accumulate_phase_cpu(
                    true, (b2 >> shift) & 3u, layer.scales[kW0][tile],
                    xr, xi, out_re, out_im);
                accumulate_phase_cpu(
                    true, (b3 >> shift) & 3u, layer.scales[kW1][tile],
                    xr, xi, out_re, out_im);
            }
        }
        y[row] = Complex{out_re, out_im};
    }
    return y;
}

inline QuantizationErrors measure_quantization_errors(
    const PackedLayer & layer,
    uint32_t seed) {
    double stage0_error = 0.0;
    double stage1_error = 0.0;
    const double count = static_cast<double>(2) * layer.m * layer.k;

    for (int matrix_id = 0; matrix_id < 2; ++matrix_id) {
        const int s0 = matrix_id == 0 ? kU0 : kW0;
        const int s1 = matrix_id == 0 ? kU1 : kW1;
        for (int row = 0; row < layer.m; ++row) {
            for (int col = 0; col < layer.k; ++col) {
                const Complex original =
                    synthetic_value(matrix_id, row, col, seed);
                const size_t tile =
                    static_cast<size_t>(row / kTile) * layer.k_tiles + col / kTile;
                const Complex q0 = decode_phase(
                    code_at(layer.codes[s0], layer.words_per_row, row, col),
                    layer.scales[s0][tile]);
                const Complex q1 = decode_phase(
                    code_at(layer.codes[s1], layer.words_per_row, row, col),
                    layer.scales[s1][tile]);
                const double e0r = original.re - q0.re;
                const double e0i = original.im - q0.im;
                const double e1r = original.re - (q0.re + q1.re);
                const double e1i = original.im - (q0.im + q1.im);
                stage0_error += e0r * e0r + e0i * e0i;
                stage1_error += e1r * e1r + e1i * e1i;
            }
        }
    }
    return QuantizationErrors{stage0_error / count, stage1_error / count};
}

inline size_t packed_weight_bytes(const PackedLayer & layer) {
    const size_t code_bytes =
        static_cast<size_t>(layer.m) * layer.words_per_row * sizeof(uint32_t) * kStreams;
    const size_t scale_bytes =
        static_cast<size_t>(layer.m_tiles) * layer.k_tiles * sizeof(Complex) * kStreams;
    return code_bytes + scale_bytes;
}

}  // namespace phase_lab
