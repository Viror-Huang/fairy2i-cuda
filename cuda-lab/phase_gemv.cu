#include "phase_gemv_common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using phase_lab::Complex;
using phase_lab::PackedLayer;
using phase_lab::kCodesPerWord;
using phase_lab::kStreams;
using phase_lab::kTile;

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t error = (call);                                       \
        if (error != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, cudaGetErrorString(error));        \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

struct KernelLayer {
    const uint32_t * codes[kStreams];
    const Complex * scales[kStreams];
    int m;
    int k;
    int words_per_row;
    int k_tiles;
};

struct DeviceLayer {
    uint32_t * codes[kStreams]{};
    Complex * scales[kStreams]{};
    Complex * x = nullptr;
    Complex * y = nullptr;
    Complex * partials = nullptr;
    KernelLayer view{};
};

template <bool IsW>
__device__ __forceinline__ void accumulate_phase(
    uint32_t code,
    const Complex & scale,
    float xr,
    float xi,
    float & out_re,
    float & out_im) {
    const bool imag_axis = (code & 2u) != 0u;
    const float magnitude = imag_axis ? scale.im : scale.re;
    const float coefficient = (code & 1u) != 0u ? magnitude : -magnitude;
    const float effective_xi = IsW ? -xi : xi;
    const float real_term = imag_axis ? -effective_xi : xr;
    const float imag_term = imag_axis ? xr : effective_xi;
    out_re = fmaf(coefficient, real_term, out_re);
    out_im = fmaf(coefficient, imag_term, out_im);
}

__device__ __forceinline__ void process_word(
    uint32_t b0,
    uint32_t b1,
    uint32_t b2,
    uint32_t b3,
    const Complex & s0,
    const Complex & s1,
    const Complex & s2,
    const Complex & s3,
    const Complex * x,
    float & out_re,
    float & out_im) {
#pragma unroll
    for (int j = 0; j < kCodesPerWord; ++j) {
        const Complex xv = x[j];
        const int shift = 2 * j;
        accumulate_phase<false>(
            (b0 >> shift) & 3u, s0, xv.re, xv.im, out_re, out_im);
        accumulate_phase<false>(
            (b1 >> shift) & 3u, s1, xv.re, xv.im, out_re, out_im);
        accumulate_phase<true>(
            (b2 >> shift) & 3u, s2, xv.re, xv.im, out_re, out_im);
        accumulate_phase<true>(
            (b3 >> shift) & 3u, s3, xv.re, xv.im, out_re, out_im);
    }
}

template <int Rows>
__device__ __forceinline__ void process_word_group(
    const uint32_t (&codes)[Rows][kStreams],
    const Complex & s0,
    const Complex & s1,
    const Complex & s2,
    const Complex & s3,
    const Complex * x,
    float (&out_re)[Rows],
    float (&out_im)[Rows]) {
#pragma unroll
    for (int j = 0; j < kCodesPerWord; ++j) {
        const Complex xv = x[j];
        const int shift = 2 * j;
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            accumulate_phase<false>(
                (codes[row][0] >> shift) & 3u, s0,
                xv.re, xv.im, out_re[row], out_im[row]);
            accumulate_phase<false>(
                (codes[row][1] >> shift) & 3u, s1,
                xv.re, xv.im, out_re[row], out_im[row]);
            accumulate_phase<true>(
                (codes[row][2] >> shift) & 3u, s2,
                xv.re, xv.im, out_re[row], out_im[row]);
            accumulate_phase<true>(
                (codes[row][3] >> shift) & 3u, s3,
                xv.re, xv.im, out_re[row], out_im[row]);
        }
    }
}

template <int Rows, int Groups>
__device__ __forceinline__ void process_word_group_ilp(
    const uint32_t (&codes)[Rows][kStreams],
    const Complex & s0,
    const Complex & s1,
    const Complex & s2,
    const Complex & s3,
    const Complex * x,
    float (&out_re)[Rows][Groups],
    float (&out_im)[Rows][Groups]) {
#pragma unroll
    for (int j = 0; j < kCodesPerWord; ++j) {
        const Complex xv = x[j];
        const int shift = 2 * j;
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            accumulate_phase<false>(
                (codes[row][0] >> shift) & 3u, s0,
                xv.re, xv.im, out_re[row][0], out_im[row][0]);
            accumulate_phase<false>(
                (codes[row][1] >> shift) & 3u, s1,
                xv.re, xv.im, out_re[row][1 & (Groups - 1)],
                out_im[row][1 & (Groups - 1)]);
            accumulate_phase<true>(
                (codes[row][2] >> shift) & 3u, s2,
                xv.re, xv.im, out_re[row][2 & (Groups - 1)],
                out_im[row][2 & (Groups - 1)]);
            accumulate_phase<true>(
                (codes[row][3] >> shift) & 3u, s3,
                xv.re, xv.im, out_re[row][3 & (Groups - 1)],
                out_im[row][3 & (Groups - 1)]);
        }
    }
}

template <int Rows, int Groups>
__device__ __forceinline__ void accumulate_group_ilp_at(
    const uint32_t (&codes)[Rows][kStreams],
    int shift,
    const Complex & s0,
    const Complex & s1,
    const Complex & s2,
    const Complex & s3,
    const Complex & xv,
    float (&out_re)[Rows][Groups],
    float (&out_im)[Rows][Groups]) {
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        accumulate_phase<false>(
            (codes[row][0] >> shift) & 3u, s0,
            xv.re, xv.im, out_re[row][0], out_im[row][0]);
        accumulate_phase<false>(
            (codes[row][1] >> shift) & 3u, s1,
            xv.re, xv.im, out_re[row][1 & (Groups - 1)],
            out_im[row][1 & (Groups - 1)]);
        accumulate_phase<true>(
            (codes[row][2] >> shift) & 3u, s2,
            xv.re, xv.im, out_re[row][2 & (Groups - 1)],
            out_im[row][2 & (Groups - 1)]);
        accumulate_phase<true>(
            (codes[row][3] >> shift) & 3u, s3,
            xv.re, xv.im, out_re[row][3 & (Groups - 1)],
            out_im[row][3 & (Groups - 1)]);
    }
}

template <int Rows, int Groups>
__device__ __forceinline__ void process_word_group_ilp_x4(
    const uint32_t (&codes)[Rows][kStreams],
    const Complex & s0,
    const Complex & s1,
    const Complex & s2,
    const Complex & s3,
    const Complex * x,
    float (&out_re)[Rows][Groups],
    float (&out_im)[Rows][Groups]) {
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
#pragma unroll
    for (int pair = 0; pair < kCodesPerWord / 2; ++pair) {
        const float4 packed = x4[pair];
        const Complex first{packed.x, packed.y};
        const Complex second{packed.z, packed.w};
        accumulate_group_ilp_at<Rows, Groups>(
            codes, 4 * pair, s0, s1, s2, s3, first, out_re, out_im);
        accumulate_group_ilp_at<Rows, Groups>(
            codes, 4 * pair + 2, s0, s1, s2, s3, second, out_re, out_im);
    }
}

__device__ __forceinline__ void warp_sum_pair(float & real, float & imag) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        real += __shfl_down_sync(0xffffffffu, real, offset);
        imag += __shfl_down_sync(0xffffffffu, imag, offset);
    }
}

__device__ __forceinline__ void load_tile_scales(
    const KernelLayer & layer,
    int row,
    int k_tile,
    Complex & s0,
    Complex & s1,
    Complex & s2,
    Complex & s3) {
    const int tile_index = (row / kTile) * layer.k_tiles + k_tile;
    s0 = layer.scales[0][tile_index];
    s1 = layer.scales[1][tile_index];
    s2 = layer.scales[2][tile_index];
    s3 = layer.scales[3][tile_index];
}

// Baseline: one CUDA thread owns an entire output row. Each lane walks a row
// at a large stride relative to its neighbors in the same warp.
__global__ __launch_bounds__(kThreads) void gemv_row_scalar(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= layer.m) {
        return;
    }
    float out_re = 0.0f;
    float out_im = 0.0f;
    const size_t row_base = static_cast<size_t>(row) * layer.words_per_row;
    for (int word = 0; word < layer.words_per_row; ++word) {
        const int k_tile = (word * kCodesPerWord) / kTile;
        Complex s0, s1, s2, s3;
        load_tile_scales(layer, row, k_tile, s0, s1, s2, s3);
        process_word(
            layer.codes[0][row_base + word],
            layer.codes[1][row_base + word],
            layer.codes[2][row_base + word],
            layer.codes[3][row_base + word],
            s0, s1, s2, s3,
            x + word * kCodesPerWord,
            out_re, out_im);
    }
    y[row] = Complex{out_re, out_im};
}

// Warp-cooperative scalar loads: adjacent lanes read adjacent packed words
// and reduce their partial sums with shuffles.
__global__ __launch_bounds__(kThreads) void gemv_warp_scalar(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= layer.m) {
        return;
    }

    float out_re = 0.0f;
    float out_im = 0.0f;
    const size_t row_base = static_cast<size_t>(row) * layer.words_per_row;
    for (int word = lane; word < layer.words_per_row; word += 32) {
        const int k_tile = (word * kCodesPerWord) / kTile;
        Complex s0, s1, s2, s3;
        load_tile_scales(layer, row, k_tile, s0, s1, s2, s3);
        process_word(
            layer.codes[0][row_base + word],
            layer.codes[1][row_base + word],
            layer.codes[2][row_base + word],
            layer.codes[3][row_base + word],
            s0, s1, s2, s3,
            x + word * kCodesPerWord,
            out_re, out_im);
    }
    warp_sum_pair(out_re, out_im);
    if (lane == 0) {
        y[row] = Complex{out_re, out_im};
    }
}

// Each lane reads one complete 64-column tile from each stream with uint4
// loads (four packed words = 64 two-bit codes). A warp covers 32 K tiles.
__global__ __launch_bounds__(kThreads) void gemv_warp_vec4(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * kWarpsPerBlock + warp;
    if (row >= layer.m) {
        return;
    }

    float out_re = 0.0f;
    float out_im = 0.0f;
    const size_t row_base = static_cast<size_t>(row) * layer.words_per_row;
    const uint4 * codes0 =
        reinterpret_cast<const uint4 *>(layer.codes[0] + row_base);
    const uint4 * codes1 =
        reinterpret_cast<const uint4 *>(layer.codes[1] + row_base);
    const uint4 * codes2 =
        reinterpret_cast<const uint4 *>(layer.codes[2] + row_base);
    const uint4 * codes3 =
        reinterpret_cast<const uint4 *>(layer.codes[3] + row_base);

    for (int k_tile = lane; k_tile < layer.k_tiles; k_tile += 32) {
        const uint4 v0 = codes0[k_tile];
        const uint4 v1 = codes1[k_tile];
        const uint4 v2 = codes2[k_tile];
        const uint4 v3 = codes3[k_tile];
        Complex s0, s1, s2, s3;
        load_tile_scales(layer, row, k_tile, s0, s1, s2, s3);
        const Complex * tile_x = x + k_tile * kTile;
        process_word(
            v0.x, v1.x, v2.x, v3.x, s0, s1, s2, s3,
            tile_x, out_re, out_im);
        process_word(
            v0.y, v1.y, v2.y, v3.y, s0, s1, s2, s3,
            tile_x + kCodesPerWord, out_re, out_im);
        process_word(
            v0.z, v1.z, v2.z, v3.z, s0, s1, s2, s3,
            tile_x + 2 * kCodesPerWord, out_re, out_im);
        process_word(
            v0.w, v1.w, v2.w, v3.w, s0, s1, s2, s3,
            tile_x + 3 * kCodesPerWord, out_re, out_im);
    }
    warp_sum_pair(out_re, out_im);
    if (lane == 0) {
        y[row] = Complex{out_re, out_im};
    }
}

template <int Rows>
__device__ __forceinline__ void run_warp_row_group(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = blockIdx.x * kWarpsPerBlock + warp;
    const int row_base = group * Rows;
    if (row_base >= layer.m) {
        return;
    }

    float out_re[Rows];
    float out_im[Rows];
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        out_re[row] = 0.0f;
        out_im[row] = 0.0f;
    }

    for (int word = lane; word < layer.words_per_row; word += 32) {
        const int k_tile = (word * kCodesPerWord) / kTile;
        Complex s0, s1, s2, s3;
        load_tile_scales(layer, row_base, k_tile, s0, s1, s2, s3);

        uint32_t codes[Rows][kStreams];
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const size_t row_offset =
                static_cast<size_t>(row_base + row) * layer.words_per_row + word;
            codes[row][0] = layer.codes[0][row_offset];
            codes[row][1] = layer.codes[1][row_offset];
            codes[row][2] = layer.codes[2][row_offset];
            codes[row][3] = layer.codes[3][row_offset];
        }
        process_word_group<Rows>(
            codes,
            s0, s1, s2, s3,
            x + word * kCodesPerWord,
            out_re, out_im);
    }

#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        warp_sum_pair(out_re[row], out_im[row]);
        if (lane == 0) {
            y[row_base + row] = Complex{out_re[row], out_im[row]};
        }
    }
}

// A warp processes Rows adjacent rows. All rows are inside one 64-row tile,
// so they share tile scales; each activation is also loaded once and reused
// across all rows in the group.
template <int Rows>
__global__ __launch_bounds__(kThreads) void gemv_warp_row_group(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    run_warp_row_group<Rows>(layer, x, y);
}

// Same mapping as row2, but force at least five resident 256-thread blocks per
// SM. This constrains registers to about 51 per thread and tests the
// occupancy-versus-recompute trade-off.
__global__ __launch_bounds__(kThreads, 5) void gemv_warp_row2_occ5(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    run_warp_row_group<2>(layer, x, y);
}

// A two-row warp with independent accumulator groups exposes more ILP. Groups
// is 2 or 4; the stream contribution is routed to stream mod Groups.
template <int Groups, bool VectorX = false>
__device__ __forceinline__ void run_warp_row2_ilp(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    constexpr int Rows = 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = blockIdx.x * kWarpsPerBlock + warp;
    const int row_base = group * Rows;
    if (row_base >= layer.m) {
        return;
    }

    float out_re[Rows][Groups];
    float out_im[Rows][Groups];
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
#pragma unroll
        for (int acc = 0; acc < Groups; ++acc) {
            out_re[row][acc] = 0.0f;
            out_im[row][acc] = 0.0f;
        }
    }

    for (int word = lane; word < layer.words_per_row; word += 32) {
        const int k_tile = (word * kCodesPerWord) / kTile;
        Complex s0, s1, s2, s3;
        load_tile_scales(layer, row_base, k_tile, s0, s1, s2, s3);

        uint32_t codes[Rows][kStreams];
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const size_t row_offset =
                static_cast<size_t>(row_base + row) * layer.words_per_row + word;
            codes[row][0] = layer.codes[0][row_offset];
            codes[row][1] = layer.codes[1][row_offset];
            codes[row][2] = layer.codes[2][row_offset];
            codes[row][3] = layer.codes[3][row_offset];
        }
        if constexpr (VectorX) {
            process_word_group_ilp_x4<Rows, Groups>(
                codes,
                s0, s1, s2, s3,
                x + word * kCodesPerWord,
                out_re, out_im);
        } else {
            process_word_group_ilp<Rows, Groups>(
                codes,
                s0, s1, s2, s3,
                x + word * kCodesPerWord,
                out_re, out_im);
        }
    }

#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        float total_re = out_re[row][0];
        float total_im = out_im[row][0];
#pragma unroll
        for (int acc = 1; acc < Groups; ++acc) {
            total_re += out_re[row][acc];
            total_im += out_im[row][acc];
        }
        warp_sum_pair(total_re, total_im);
        if (lane == 0) {
            y[row_base + row] = Complex{total_re, total_im};
        }
    }
}

template <int Groups>
__global__ __launch_bounds__(kThreads) void gemv_warp_row2_ilp(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    run_warp_row2_ilp<Groups>(layer, x, y);
}

// Keep the ILP mapping but constrain registers to the same 64-register
// occupancy point as the original row2 kernel.
__global__ __launch_bounds__(kThreads, 4) void gemv_warp_row2_ilp4_occ4(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    run_warp_row2_ilp<4>(layer, x, y);
}

__global__ __launch_bounds__(kThreads) void gemv_warp_row2_ilp4_x4(
    KernelLayer layer,
    const Complex * x,
    Complex * y) {
    run_warp_row2_ilp<4, true>(layer, x, y);
}

template <int Splits>
__global__ __launch_bounds__(kThreads) void gemv_warp_row2_ilp4x4_splitk(
    KernelLayer layer,
    const Complex * x,
    Complex * partials) {
    constexpr int Rows = 2;
    constexpr int Groups = 4;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * kWarpsPerBlock + warp;
    const int group = global_warp / Splits;
    const int split = global_warp % Splits;
    const int row_base = group * Rows;
    if (row_base >= layer.m) {
        return;
    }

    float out_re[Rows][Groups];
    float out_im[Rows][Groups];
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
#pragma unroll
        for (int acc = 0; acc < Groups; ++acc) {
            out_re[row][acc] = 0.0f;
            out_im[row][acc] = 0.0f;
        }
    }

    const int words_per_split =
        (layer.words_per_row + Splits - 1) / Splits;
    const int word_begin = split * words_per_split;
    const int word_end =
        min(layer.words_per_row, word_begin + words_per_split);
    for (int word = word_begin + lane; word < word_end; word += 32) {
        const int k_tile = (word * kCodesPerWord) / kTile;
        Complex s0, s1, s2, s3;
        load_tile_scales(layer, row_base, k_tile, s0, s1, s2, s3);

        uint32_t codes[Rows][kStreams];
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const size_t row_offset =
                static_cast<size_t>(row_base + row) * layer.words_per_row + word;
            codes[row][0] = layer.codes[0][row_offset];
            codes[row][1] = layer.codes[1][row_offset];
            codes[row][2] = layer.codes[2][row_offset];
            codes[row][3] = layer.codes[3][row_offset];
        }
        process_word_group_ilp_x4<Rows, Groups>(
            codes,
            s0, s1, s2, s3,
            x + word * kCodesPerWord,
            out_re, out_im);
    }

#pragma unroll
    for (int row = 0; row < Rows; ++row) {
        float total_re = out_re[row][0];
        float total_im = out_im[row][0];
#pragma unroll
        for (int acc = 1; acc < Groups; ++acc) {
            total_re += out_re[row][acc];
            total_im += out_im[row][acc];
        }
        warp_sum_pair(total_re, total_im);
        if (lane == 0) {
            partials[static_cast<size_t>(split) * layer.m + row_base + row] =
                Complex{total_re, total_im};
        }
    }
}

template <int Splits>
__global__ __launch_bounds__(kThreads) void reduce_split_k(
    const Complex * partials,
    Complex * y,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) {
        return;
    }
    float total_re = 0.0f;
    float total_im = 0.0f;
#pragma unroll
    for (int split = 0; split < Splits; ++split) {
        const Complex value =
            partials[static_cast<size_t>(split) * m + row];
        total_re += value.re;
        total_im += value.im;
    }
    y[row] = Complex{total_re, total_im};
}

struct ErrorReport {
    double max_abs;
    double max_relative_to_peak;
};

ErrorReport compare_outputs(
    const std::vector<Complex> & reference,
    const std::vector<Complex> & actual) {
    double max_abs = 0.0;
    double peak = 1.0;
    for (size_t i = 0; i < reference.size(); ++i) {
        peak = std::max(peak, std::fabs(static_cast<double>(reference[i].re)));
        peak = std::max(peak, std::fabs(static_cast<double>(reference[i].im)));
        max_abs = std::max(
            max_abs,
            std::fabs(static_cast<double>(reference[i].re) - actual[i].re));
        max_abs = std::max(
            max_abs,
            std::fabs(static_cast<double>(reference[i].im) - actual[i].im));
    }
    return ErrorReport{max_abs, max_abs / peak};
}

void allocate_device_layer(const PackedLayer & host, DeviceLayer & device) {
    for (int stream = 0; stream < kStreams; ++stream) {
        const size_t code_bytes =
            host.codes[stream].size() * sizeof(host.codes[stream][0]);
        const size_t scale_bytes =
            host.scales[stream].size() * sizeof(host.scales[stream][0]);
        CUDA_CHECK(cudaMalloc(&device.codes[stream], code_bytes));
        CUDA_CHECK(cudaMalloc(&device.scales[stream], scale_bytes));
        CUDA_CHECK(cudaMemcpy(
            device.codes[stream],
            host.codes[stream].data(),
            code_bytes,
            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            device.scales[stream],
            host.scales[stream].data(),
            scale_bytes,
            cudaMemcpyHostToDevice));
        device.view.codes[stream] = device.codes[stream];
        device.view.scales[stream] = device.scales[stream];
    }
    device.view.m = host.m;
    device.view.k = host.k;
    device.view.words_per_row = host.words_per_row;
    device.view.k_tiles = host.k_tiles;
    CUDA_CHECK(cudaMalloc(&device.x, sizeof(Complex) * host.k));
    CUDA_CHECK(cudaMalloc(&device.y, sizeof(Complex) * host.m));
    CUDA_CHECK(cudaMalloc(&device.partials, sizeof(Complex) * host.m * 4));
}

void free_device_layer(DeviceLayer & device) {
    for (int stream = 0; stream < kStreams; ++stream) {
        cudaFree(device.codes[stream]);
        cudaFree(device.scales[stream]);
    }
    cudaFree(device.x);
    cudaFree(device.y);
    cudaFree(device.partials);
}

enum class VariantId {
    RowScalar,
    WarpScalar,
    WarpVec4,
    WarpRow2,
    WarpRow4,
    WarpRow2Occ5,
    WarpRow2Ilp2,
    WarpRow2Ilp4,
    WarpRow2Ilp4Occ4,
    WarpRow2Ilp4X4,
    WarpRow2Ilp4X4SplitK2,
    WarpRow2Ilp4X4SplitK4,
};

void launch_kernel(
    VariantId variant,
    const KernelLayer & layer,
    const Complex * x,
    Complex * y,
    Complex * partials,
    cudaStream_t stream = 0) {
    switch (variant) {
        case VariantId::RowScalar: {
            const int blocks = (layer.m + kThreads - 1) / kThreads;
            gemv_row_scalar<<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpScalar: {
            const int blocks = (layer.m + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_scalar<<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpVec4: {
            const int blocks = (layer.m + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_vec4<<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow2: {
            const int groups = layer.m / 2;
            const int blocks = (groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row_group<2><<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow4: {
            const int groups = layer.m / 4;
            const int blocks = (groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row_group<4><<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow2Occ5: {
            const int groups = layer.m / 2;
            const int blocks = (groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row2_occ5<<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow2Ilp2: {
            const int groups = layer.m / 2;
            const int blocks = (groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row2_ilp<2><<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow2Ilp4: {
            const int groups = layer.m / 2;
            const int blocks = (groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row2_ilp<4><<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow2Ilp4Occ4: {
            const int groups = layer.m / 2;
            const int blocks = (groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row2_ilp4_occ4<<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow2Ilp4X4: {
            const int groups = layer.m / 2;
            const int blocks = (groups + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row2_ilp4_x4<<<blocks, kThreads, 0, stream>>>(layer, x, y);
            break;
        }
        case VariantId::WarpRow2Ilp4X4SplitK2: {
            const int groups = layer.m / 2;
            const int warps = groups * 2;
            const int blocks = (warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row2_ilp4x4_splitk<2><<<blocks, kThreads, 0, stream>>>(
                layer, x, partials);
            const int reduce_blocks = (layer.m + kThreads - 1) / kThreads;
            reduce_split_k<2><<<reduce_blocks, kThreads, 0, stream>>>(
                partials, y, layer.m);
            break;
        }
        case VariantId::WarpRow2Ilp4X4SplitK4: {
            const int groups = layer.m / 2;
            const int warps = groups * 4;
            const int blocks = (warps + kWarpsPerBlock - 1) / kWarpsPerBlock;
            gemv_warp_row2_ilp4x4_splitk<4><<<blocks, kThreads, 0, stream>>>(
                layer, x, partials);
            const int reduce_blocks = (layer.m + kThreads - 1) / kThreads;
            reduce_split_k<4><<<reduce_blocks, kThreads, 0, stream>>>(
                partials, y, layer.m);
            break;
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

struct TimingStats {
    double median_ms;
    double min_ms;
    double p95_ms;
    double max_ms;
};

TimingStats benchmark_kernel(
    VariantId variant,
    const KernelLayer & layer,
    const Complex * x,
    Complex * y,
    Complex * partials,
    int warmup,
    int iterations) {
    for (int i = 0; i < warmup; ++i) {
        launch_kernel(variant, layer, x, y, partials);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cudaEvent_t> starts(iterations);
    std::vector<cudaEvent_t> stops(iterations);
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventCreate(&starts[i]));
        CUDA_CHECK(cudaEventCreate(&stops[i]));
    }
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventRecord(starts[i]));
        launch_kernel(variant, layer, x, y, partials);
        CUDA_CHECK(cudaEventRecord(stops[i]));
    }
    CUDA_CHECK(cudaEventSynchronize(stops.back()));

    std::vector<float> samples(iterations);
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventElapsedTime(&samples[i], starts[i], stops[i]));
        CUDA_CHECK(cudaEventDestroy(starts[i]));
        CUDA_CHECK(cudaEventDestroy(stops[i]));
    }
    std::sort(samples.begin(), samples.end());
    const int p95_index = std::min(
        iterations - 1,
        static_cast<int>(0.95 * static_cast<double>(iterations - 1)));
    return TimingStats{
        samples[iterations / 2],
        samples.front(),
        samples[p95_index],
        samples.back(),
    };
}

struct Variant {
    const char * name;
    VariantId id;
};

void print_usage(const char * argv0) {
    std::fprintf(
        stderr,
        "usage: %s [--m N] [--k N] [--warmup N] [--iters N] [--seed N]\n",
        argv0);
}

}  // namespace

#ifndef PHASE_GEMV_NO_MAIN
int main(int argc, char ** argv) {
    int m = 4096;
    int k = 4096;
    int warmup = 20;
    int iterations = 200;
    uint32_t seed = 0x20261219u;

    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) {
            print_usage(argv[0]);
            return 2;
        }
        const std::string arg = argv[i];
        const int value = std::atoi(argv[i + 1]);
        if (arg == "--m") {
            m = value;
        } else if (arg == "--k") {
            k = value;
        } else if (arg == "--warmup") {
            warmup = value;
        } else if (arg == "--iters") {
            iterations = value;
        } else if (arg == "--seed") {
            seed = static_cast<uint32_t>(value);
        } else {
            print_usage(argv[0]);
            return 2;
        }
    }
    if (m <= 0 || k <= 0 || warmup < 0 || iterations <= 0) {
        print_usage(argv[0]);
        return 2;
    }

    try {
        const PackedLayer host = phase_lab::build_synthetic_layer(m, k, seed);
        const std::vector<Complex> x_complex =
            phase_lab::build_synthetic_input(k, seed ^ 0x2468ace0u);

        std::printf("phase-code complex GEMV CUDA lab\n");
        int runtime_version = 0;
        int driver_version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
        CUDA_CHECK(cudaDriverGetVersion(&driver_version));
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
        std::printf(
            "gpu=%s cc=%d.%d sms=%d cuda_runtime=%d cuda_driver=%d\n",
            props.name,
            props.major,
            props.minor,
            props.multiProcessorCount,
            runtime_version,
            driver_version);
        std::printf(
            "shape=%dx%d packed=%.2fMiB warmup=%d iters=%d seed=%u\n",
            m,
            k,
            static_cast<double>(phase_lab::packed_weight_bytes(host)) /
                (1024.0 * 1024.0),
            warmup,
            iterations,
            seed);

        DeviceLayer device;
        allocate_device_layer(host, device);
        CUDA_CHECK(cudaMemcpy(
            device.x,
            x_complex.data(),
            sizeof(Complex) * k,
            cudaMemcpyHostToDevice));

        const std::vector<Complex> reference =
            phase_lab::cpu_gemv_direct(host, x_complex);
        const std::vector<Variant> variants = {
            {"row_scalar", VariantId::RowScalar},
            {"warp_scalar", VariantId::WarpScalar},
            {"warp_vec4", VariantId::WarpVec4},
            {"warp_row2", VariantId::WarpRow2},
            {"warp_row4", VariantId::WarpRow4},
            {"warp_row2_occ5", VariantId::WarpRow2Occ5},
            {"warp_row2_ilp2", VariantId::WarpRow2Ilp2},
            {"warp_row2_ilp4", VariantId::WarpRow2Ilp4},
            {"warp_row2_ilp4o4", VariantId::WarpRow2Ilp4Occ4},
            {"warp_row2_ilp4x4", VariantId::WarpRow2Ilp4X4},
            {"warp_row2_ilp4x4_sk2", VariantId::WarpRow2Ilp4X4SplitK2},
            {"warp_row2_ilp4x4_sk4", VariantId::WarpRow2Ilp4X4SplitK4},
        };

        double baseline_median = 0.0;
        bool have_baseline = false;
        bool all_correct = true;
        for (size_t index = 0; index < variants.size(); ++index) {
            const Variant & variant = variants[index];
            CUDA_CHECK(cudaMemset(device.y, 0, sizeof(Complex) * m));
            launch_kernel(
                variant.id, device.view, device.x, device.y, device.partials);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<Complex> actual(m);
            CUDA_CHECK(cudaMemcpy(
                actual.data(),
                device.y,
                sizeof(Complex) * m,
                cudaMemcpyDeviceToHost));
            const ErrorReport error = compare_outputs(reference, actual);
            const bool pass =
                error.max_abs <= 1.0e-3 || error.max_relative_to_peak <= 2.0e-4;
            all_correct = all_correct && pass;
            std::printf(
                "verify variant=%s max_abs=%.9g peak_rel=%.9g status=%s\n",
                variant.name,
                error.max_abs,
                error.max_relative_to_peak,
                pass ? "PASS" : "FAIL");
        }
        if (!all_correct) {
            free_device_layer(device);
            return 1;
        }

        const double packed_bytes =
            static_cast<double>(phase_lab::packed_weight_bytes(host));
        std::printf("benchmark warm-cache logical packed bytes=%.0f\n", packed_bytes);
        std::printf("variant                    median_ms   min_ms   p95_ms   max_ms    GB/s\n");
        for (const Variant & variant : variants) {
            const TimingStats stats = benchmark_kernel(
                variant.id,
                device.view,
                device.x,
                device.y,
                device.partials,
                warmup,
                iterations);
            if (!have_baseline) {
                baseline_median = stats.median_ms;
                have_baseline = true;
            }
            const double gbps =
                packed_bytes / (stats.median_ms * 1.0e6);
            const double speedup = baseline_median / stats.median_ms;
            std::printf(
                "%-26s %9.4f %8.4f %8.4f %8.4f %7.1f  speedup=%.2fx\n",
                variant.name,
                stats.median_ms,
                stats.min_ms,
                stats.p95_ms,
                stats.max_ms,
                gbps,
                speedup);
        }
        free_device_layer(device);
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
#endif
