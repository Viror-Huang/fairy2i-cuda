#include "phase_gemv_common.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {

double max_abs_difference(
    const std::vector<phase_lab::Complex> & a,
    const std::vector<phase_lab::Complex> & b) {
    double result = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        result = std::max(result, std::fabs(static_cast<double>(a[i].re) - b[i].re));
        result = std::max(result, std::fabs(static_cast<double>(a[i].im) - b[i].im));
    }
    return result;
}

}  // namespace

int main() {
    using namespace phase_lab;
    constexpr int m = 128;
    constexpr int k = 128;
    constexpr uint32_t seed = 0x13579bdfu;

    const PackedLayer layer = build_synthetic_layer(m, k, seed);
    const std::vector<Complex> x = build_synthetic_input(k, seed ^ 0x2468ace0u);
    const std::vector<Complex> direct = cpu_gemv_direct(layer, x);
    const std::vector<Complex> branchless = cpu_gemv_branchless(layer, x);
    const double kernel_formula_diff = max_abs_difference(direct, branchless);

    const QuantizationErrors errors = measure_quantization_errors(layer, seed);
    const double reduction = 1.0 - errors.stage1_mse / errors.stage0_mse;

    std::printf("phase-code CPU reference\n");
    std::printf("shape=%dx%d streams=%d packed_bytes=%zu\n",
                m, k, kStreams, packed_weight_bytes(layer));
    std::printf("direct_vs_branchless_max_abs=%.9g\n", kernel_formula_diff);
    std::printf("stage0_mse=%.9g stage1_mse=%.9g residual_reduction=%.2f%%\n",
                errors.stage0_mse, errors.stage1_mse, reduction * 100.0);

    if (!std::isfinite(kernel_formula_diff) || kernel_formula_diff > 5.0e-4) {
        std::fprintf(stderr, "FAIL: branchless formula disagrees with direct reference\n");
        return 1;
    }
    if (!(errors.stage0_mse > 0.0) || !(errors.stage1_mse < errors.stage0_mse)) {
        std::fprintf(stderr, "FAIL: second residual stage did not reduce MSE\n");
        return 1;
    }
    if (layer.codes[kU0].size() != static_cast<size_t>(m) * layer.words_per_row) {
        std::fprintf(stderr, "FAIL: unexpected packed code size\n");
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
