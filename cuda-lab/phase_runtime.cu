#define PHASE_GEMV_NO_MAIN
#include "phase_gemv.cu"
#include <cuda_profiler_api.h>

#include <chrono>

namespace {

struct WorkloadSpec {
    const char * name;
    int layers;
    int m;
    int k;
    uint32_t seed;
};

struct RuntimeStack {
    std::vector<DeviceLayer> layers;
    size_t packed_bytes = 0;
};

enum class DispatchPolicy {
    Auto,
    NoSplit,
};

VariantId select_variant(const KernelLayer & layer, DispatchPolicy policy) {
    if (policy == DispatchPolicy::NoSplit) {
        return VariantId::WarpRow2Ilp4X4;
    }
    // Lab policy taken from the H20 sweep: launch/reduce overhead wins for
    // tiny layers, sk2 helps the 4K-middle point, and sk4 helps the largest
    // rows. Other M values keep the lower-overhead non-split path.
    if (layer.m >= 12288) {
        return VariantId::WarpRow2Ilp4X4SplitK4;
    }
    if (layer.m >= 3072 && layer.m < 8192) {
        return VariantId::WarpRow2Ilp4X4SplitK2;
    }
    return VariantId::WarpRow2Ilp4X4;
}

int device_kernels_for_variant(VariantId variant) {
    return variant == VariantId::WarpRow2Ilp4X4SplitK2 ||
                   variant == VariantId::WarpRow2Ilp4X4SplitK4
        ? 2
        : 1;
}

RuntimeStack build_runtime_stack(
    const WorkloadSpec & spec,
    DispatchPolicy policy) {
    RuntimeStack stack;
    stack.layers.resize(spec.layers);
    for (int i = 0; i < spec.layers; ++i) {
        const PackedLayer host = phase_lab::build_synthetic_layer(
            spec.m,
            spec.k,
            spec.seed + static_cast<uint32_t>(i) * 0x9e3779b9u);
        stack.packed_bytes += phase_lab::packed_weight_bytes(host);
        allocate_device_layer(host, stack.layers[i]);
        (void) policy;
    }
    return stack;
}

void free_runtime_stack(RuntimeStack & stack) {
    for (DeviceLayer & layer : stack.layers) {
        free_device_layer(layer);
    }
}

void launch_runtime_forward(
    RuntimeStack & stack,
    DispatchPolicy policy,
    cudaStream_t stream) {
    for (size_t i = 0; i < stack.layers.size(); ++i) {
        DeviceLayer & layer = stack.layers[i];
        const Complex * input = i == 0
            ? layer.x
            : stack.layers[i - 1].y;
        const VariantId variant = select_variant(layer.view, policy);
        launch_kernel(
            variant,
            layer.view,
            input,
            layer.y,
            layer.partials,
            stream);
    }
}

template <typename Launch>
TimingStats time_forward(
    Launch launch,
    cudaStream_t stream,
    int warmup,
    int iterations) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<cudaEvent_t> starts(iterations);
    std::vector<cudaEvent_t> stops(iterations);
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventCreate(&starts[i]));
        CUDA_CHECK(cudaEventCreate(&stops[i]));
    }
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventRecord(starts[i], stream));
        launch();
        CUDA_CHECK(cudaEventRecord(stops[i], stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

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

template <typename Launch>
double sustained_wall_ms(
    Launch launch,
    cudaStream_t stream,
    int iterations) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto stop = std::chrono::steady_clock::now();
    const std::chrono::duration<double, std::milli> elapsed = stop - start;
    return elapsed.count() / iterations;
}

bool run_workload(
    const WorkloadSpec & spec,
    DispatchPolicy policy,
    int warmup,
    int iterations,
    bool profile_only) {
    RuntimeStack stack = build_runtime_stack(spec, policy);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    const std::vector<Complex> input =
        phase_lab::build_synthetic_input(spec.k, spec.seed ^ 0x2468ace0u);
    CUDA_CHECK(cudaMemcpy(
        stack.layers[0].x,
        input.data(),
        sizeof(Complex) * spec.k,
        cudaMemcpyHostToDevice));

    const int kernels_per_forward =
        spec.layers *
        device_kernels_for_variant(select_variant(stack.layers[0].view, policy));
    const char * variant_name =
        select_variant(stack.layers[0].view, policy) ==
                VariantId::WarpRow2Ilp4X4SplitK2
            ? "warp_row2_ilp4x4_sk2"
            : select_variant(stack.layers[0].view, policy) ==
                      VariantId::WarpRow2Ilp4X4SplitK4
            ? "warp_row2_ilp4x4_sk4"
            : "warp_row2_ilp4x4";

    launch_runtime_forward(stack, policy, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<Complex> eager_output(spec.m);
    CUDA_CHECK(cudaMemcpy(
        eager_output.data(),
        stack.layers.back().y,
        sizeof(Complex) * spec.m,
        cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(
        stream, cudaStreamCaptureModeThreadLocal));
    launch_runtime_forward(stack, policy, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));

    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<Complex> graph_output(spec.m);
    CUDA_CHECK(cudaMemcpy(
        graph_output.data(),
        stack.layers.back().y,
        sizeof(Complex) * spec.m,
        cudaMemcpyDeviceToHost));
    const ErrorReport graph_error = compare_outputs(eager_output, graph_output);
    const bool graph_pass =
        graph_error.max_abs <= 1.0e-3 ||
        graph_error.max_relative_to_peak <= 2.0e-4;

    const auto eager_launch = [&]() {
        launch_runtime_forward(stack, policy, stream);
    };
    const auto graph_launch = [&]() {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    };

    std::printf(
        "workload=%s layers=%d shape=%dx%d packed=%.2fMiB policy=%s\n",
        spec.name,
        spec.layers,
        spec.m,
        spec.k,
        static_cast<double>(stack.packed_bytes) / (1024.0 * 1024.0),
        variant_name);
    std::printf(
        "system device_kernels=%d eager_host_launches=%d graph_host_launches=1\n",
        kernels_per_forward,
        kernels_per_forward);
    std::printf(
        "verify graph_vs_eager max_abs=%.9g peak_rel=%.9g status=%s\n",
        graph_error.max_abs,
        graph_error.max_relative_to_peak,
        graph_pass ? "PASS" : "FAIL");

    if (profile_only) {
        CUDA_CHECK(cudaProfilerStart());
        eager_launch();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        graph_launch();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaProfilerStop());
        std::printf(
            "profile_capture eager_once=1 graph_once=1 device_kernels_per_forward=%d\n",
            kernels_per_forward);
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(stream));
        free_runtime_stack(stack);
        return graph_pass;
    }

    const TimingStats eager = time_forward(
        eager_launch, stream, warmup, iterations);
    const TimingStats graph_stats = time_forward(
        graph_launch, stream, warmup, iterations);
    const double eager_wall = sustained_wall_ms(
        eager_launch, stream, iterations);
    const double graph_wall = sustained_wall_ms(
        graph_launch, stream, iterations);

    std::printf(
        "mode          median_ms   min_ms   p95_ms   max_ms   wall_ms\n");
    std::printf(
        "eager          %9.4f %8.4f %8.4f %8.4f %8.4f\n",
        eager.median_ms,
        eager.min_ms,
        eager.p95_ms,
        eager.max_ms,
        eager_wall);
    std::printf(
        "cuda_graph     %9.4f %8.4f %8.4f %8.4f %8.4f\n",
        graph_stats.median_ms,
        graph_stats.min_ms,
        graph_stats.p95_ms,
        graph_stats.max_ms,
        graph_wall);
    std::printf(
        "graph_speedup event=%.3fx wall=%.3fx\n",
        eager.median_ms / graph_stats.median_ms,
        eager_wall / graph_wall);

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    free_runtime_stack(stack);
    return graph_pass;
}

void print_runtime_usage(const char * argv0) {
    std::fprintf(
        stderr,
        "usage: %s [--workload small8|square4|all] [--warmup N] [--iters N] "
        "[--profile-only]\n",
        argv0);
}

}  // namespace

int main(int argc, char ** argv) {
    std::string workload = "all";
    int warmup = 30;
    int iterations = 300;
    bool profile_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--profile-only") {
            profile_only = true;
        } else if (arg == "--workload" || arg == "--warmup" ||
                   arg == "--iters") {
            if (i + 1 >= argc) {
                print_runtime_usage(argv[0]);
                return 2;
            }
            const std::string value = argv[++i];
            if (arg == "--workload") {
                workload = value;
            } else if (arg == "--warmup") {
                warmup = std::atoi(value.c_str());
            } else {
                iterations = std::atoi(value.c_str());
            }
        } else {
            print_runtime_usage(argv[0]);
            return 2;
        }
    }
    if (warmup < 0 || iterations <= 0 ||
        (workload != "all" && workload != "small8" &&
         workload != "square4")) {
        print_runtime_usage(argv[0]);
        return 2;
    }

    try {
        std::printf("phase-code multi-layer runtime lab\n");
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
        std::printf(
            "gpu=%s cc=%d.%d sms=%d\n",
            props.name,
            props.major,
            props.minor,
            props.multiProcessorCount);

        const WorkloadSpec workloads[] = {
            {"small8", 8, 1024, 1024, 0x20261219u},
            {"square4", 4, 4096, 4096, 0x10261219u},
        };
        bool all_pass = true;
        for (const WorkloadSpec & spec : workloads) {
            if (workload != "all" && workload != spec.name) {
                continue;
            }
            all_pass = run_workload(
                spec, DispatchPolicy::Auto, warmup, iterations, profile_only) &&
                all_pass;
        }
        if (!all_pass) {
            return 1;
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
