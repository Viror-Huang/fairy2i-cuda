#define PHASE_GEMV_NO_MAIN
#include "phase_gemv.cu"

#include <chrono>
#include <deque>
#include <thread>

namespace {

using phase_lab::Complex;
using phase_lab::PackedLayer;

constexpr int kSchedulerLayers = 8;
constexpr int kSchedulerSize = 1024;
constexpr int kMaxRequests = 8;
constexpr int kBurstJobs = 64;
constexpr int kOpenLoopJobs = 128;

struct WeightLayer {
    uint32_t * codes[kStreams]{};
    Complex * scales[kStreams]{};
    KernelLayer view{};
};

struct ModelWeights {
    std::vector<WeightLayer> layers;
    size_t packed_bytes = 0;
};

struct BufferLayer {
    Complex * x = nullptr;
    Complex * y = nullptr;
    Complex * partials = nullptr;
};

struct RequestState {
    std::vector<BufferLayer> layers;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    cudaEvent_t done_event = nullptr;
    Complex * host_input = nullptr;
    Complex * host_output = nullptr;
    uint32_t input_seed = 0;
};

void allocate_weight_layer(
    const PackedLayer & host,
    WeightLayer & device) {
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
}

void free_weight_layer(WeightLayer & layer) {
    for (int stream = 0; stream < kStreams; ++stream) {
        cudaFree(layer.codes[stream]);
        cudaFree(layer.scales[stream]);
    }
}

ModelWeights build_model_weights() {
    ModelWeights model;
    model.layers.resize(kSchedulerLayers);
    for (int i = 0; i < kSchedulerLayers; ++i) {
        const PackedLayer host = phase_lab::build_synthetic_layer(
            kSchedulerSize,
            kSchedulerSize,
            0x30261219u + static_cast<uint32_t>(i) * 0x9e3779b9u);
        model.packed_bytes += phase_lab::packed_weight_bytes(host);
        allocate_weight_layer(host, model.layers[i]);
    }
    return model;
}

void free_model_weights(ModelWeights & model) {
    for (WeightLayer & layer : model.layers) {
        free_weight_layer(layer);
    }
}

void allocate_request(
    const ModelWeights & model,
    int request_index,
    RequestState & request) {
    request.layers.resize(model.layers.size());
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const KernelLayer & view = model.layers[i].view;
        CUDA_CHECK(cudaMalloc(&request.layers[i].x, sizeof(Complex) * view.k));
        CUDA_CHECK(cudaMalloc(&request.layers[i].y, sizeof(Complex) * view.m));
        CUDA_CHECK(cudaMalloc(
            &request.layers[i].partials, sizeof(Complex) * view.m * 4));
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(
        &request.stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaHostAlloc(
        &request.host_input,
        sizeof(Complex) * kSchedulerSize,
        cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(
        &request.host_output,
        sizeof(Complex) * kSchedulerSize,
        cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(
        &request.done_event, cudaEventDisableTiming));
    request.input_seed =
        0x50261219u + static_cast<uint32_t>(request_index) * 0x85ebca6bu;
}

void free_request(RequestState & request) {
    if (request.graph_exec != nullptr) {
        cudaGraphExecDestroy(request.graph_exec);
    }
    if (request.graph != nullptr) {
        cudaGraphDestroy(request.graph);
    }
    if (request.stream != nullptr) {
        cudaStreamDestroy(request.stream);
    }
    if (request.done_event != nullptr) {
        cudaEventDestroy(request.done_event);
    }
    cudaFreeHost(request.host_input);
    cudaFreeHost(request.host_output);
    for (BufferLayer & layer : request.layers) {
        cudaFree(layer.x);
        cudaFree(layer.y);
        cudaFree(layer.partials);
    }
}

void launch_request(
    const ModelWeights & model,
    const RequestState & request,
    cudaStream_t stream) {
    for (size_t i = 0; i < model.layers.size(); ++i) {
        const KernelLayer & weights = model.layers[i].view;
        const BufferLayer & buffers = request.layers[i];
        const Complex * input = i == 0
            ? buffers.x
            : request.layers[i - 1].y;
        launch_kernel(
            VariantId::WarpRow2Ilp4X4,
            weights,
            input,
            buffers.y,
            buffers.partials,
            stream);
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

void synchronize_all(
    const std::vector<RequestState> & requests,
    int count,
    cudaStream_t coordinator) {
    for (int i = 0; i < count; ++i) {
        CUDA_CHECK(cudaStreamSynchronize(requests[i].stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(coordinator));
}

double measure_batch(
    const std::vector<RequestState> & requests,
    int request_count,
    bool concurrent,
    cudaStream_t coordinator,
    int warmup,
    int samples) {
    const auto run_once = [&]() {
        if (concurrent) {
            for (int i = 0; i < request_count; ++i) {
                CUDA_CHECK(cudaGraphLaunch(
                    requests[i].graph_exec, requests[i].stream));
            }
            for (int i = 0; i < request_count; ++i) {
                CUDA_CHECK(cudaStreamSynchronize(requests[i].stream));
            }
        } else {
            for (int i = 0; i < request_count; ++i) {
                CUDA_CHECK(cudaGraphLaunch(
                    requests[i].graph_exec, coordinator));
            }
            CUDA_CHECK(cudaStreamSynchronize(coordinator));
        }
    };

    for (int i = 0; i < warmup; ++i) {
        run_once();
    }

    std::vector<double> timings(samples);
    for (int sample = 0; sample < samples; ++sample) {
        synchronize_all(requests, request_count, coordinator);
        const auto start = std::chrono::steady_clock::now();
        run_once();
        const auto stop = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = stop - start;
        timings[sample] = elapsed.count();
    }
    return median(timings);
}

void submit_io_batch(
    const std::vector<RequestState> & requests,
    int request_count,
    bool concurrent,
    cudaStream_t coordinator) {
    if (concurrent) {
        for (int i = 0; i < request_count; ++i) {
            const RequestState & request = requests[i];
            CUDA_CHECK(cudaMemcpyAsync(
                request.layers[0].x,
                request.host_input,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyHostToDevice,
                request.stream));
            CUDA_CHECK(cudaGraphLaunch(
                request.graph_exec, request.stream));
            CUDA_CHECK(cudaMemcpyAsync(
                request.host_output,
                request.layers.back().y,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyDeviceToHost,
                request.stream));
        }
        for (int i = 0; i < request_count; ++i) {
            CUDA_CHECK(cudaStreamSynchronize(requests[i].stream));
        }
    } else {
        for (int i = 0; i < request_count; ++i) {
            const RequestState & request = requests[i];
            CUDA_CHECK(cudaMemcpyAsync(
                request.layers[0].x,
                request.host_input,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyHostToDevice,
                coordinator));
            CUDA_CHECK(cudaGraphLaunch(
                request.graph_exec, coordinator));
            CUDA_CHECK(cudaMemcpyAsync(
                request.host_output,
                request.layers.back().y,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyDeviceToHost,
                coordinator));
        }
        CUDA_CHECK(cudaStreamSynchronize(coordinator));
    }
}

double measure_io_batch(
    const std::vector<RequestState> & requests,
    int request_count,
    bool concurrent,
    cudaStream_t coordinator,
    int warmup,
    int samples) {
    for (int i = 0; i < warmup; ++i) {
        submit_io_batch(
            requests, request_count, concurrent, coordinator);
    }
    std::vector<double> timings(samples);
    for (int sample = 0; sample < samples; ++sample) {
        synchronize_all(requests, request_count, coordinator);
        const auto start = std::chrono::steady_clock::now();
        submit_io_batch(
            requests, request_count, concurrent, coordinator);
        const auto stop = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = stop - start;
        timings[sample] = elapsed.count();
    }
    return median(timings);
}

struct QueueResult {
    double total_ms;
    double throughput_rps;
    double p50_ms;
    double p95_ms;
    double worst_error;
};

double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(
        fraction * static_cast<double>(values.size() - 1));
    return values[index];
}

QueueResult run_burst_queue(
    std::vector<RequestState> & requests,
    int concurrency,
    const std::vector<std::vector<Complex>> & job_inputs,
    const std::vector<std::vector<Complex>> & references,
    int warmup,
    int samples) {
    std::vector<std::vector<Complex>> job_outputs(
        kBurstJobs, std::vector<Complex>(kSchedulerSize));
    std::vector<double> all_latencies;
    all_latencies.reserve(static_cast<size_t>(kBurstJobs) * samples);

    const auto run_once = [&](std::vector<double> * latencies) {
        for (int r = 0; r < concurrency; ++r) {
            CUDA_CHECK(cudaStreamSynchronize(requests[r].stream));
        }
        const auto start = std::chrono::steady_clock::now();
        std::vector<int> current_job(concurrency, -1);
        int next_job = 0;
        int completed = 0;

        const auto submit = [&](int slot, int job) {
            RequestState & request = requests[slot];
            std::memcpy(
                request.host_input,
                job_inputs[job].data(),
                sizeof(Complex) * kSchedulerSize);
            CUDA_CHECK(cudaMemcpyAsync(
                request.layers[0].x,
                request.host_input,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyHostToDevice,
                request.stream));
            CUDA_CHECK(cudaGraphLaunch(
                request.graph_exec, request.stream));
            CUDA_CHECK(cudaMemcpyAsync(
                request.host_output,
                request.layers.back().y,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyDeviceToHost,
                request.stream));
            CUDA_CHECK(cudaEventRecord(
                request.done_event, request.stream));
            current_job[slot] = job;
        };

        for (int r = 0; r < concurrency; ++r) {
            submit(r, next_job++);
        }

        while (completed < kBurstJobs) {
            bool progressed = false;
            for (int r = 0; r < concurrency; ++r) {
                if (current_job[r] < 0) {
                    continue;
                }
                const cudaError_t status =
                    cudaEventQuery(requests[r].done_event);
                if (status == cudaErrorNotReady) {
                    continue;
                }
                if (status != cudaSuccess) {
                    CUDA_CHECK(status);
                }
                const int job = current_job[r];
                const auto now = std::chrono::steady_clock::now();
                const std::chrono::duration<double, std::milli> latency =
                    now - start;
                if (latencies != nullptr) {
                    (*latencies)[job] = latency.count();
                }
                std::memcpy(
                    job_outputs[job].data(),
                    requests[r].host_output,
                    sizeof(Complex) * kSchedulerSize);
                ++completed;
                progressed = true;
                if (next_job < kBurstJobs) {
                    submit(r, next_job++);
                } else {
                    current_job[r] = -1;
                }
            }
            if (!progressed) {
                std::this_thread::yield();
            }
        }
        const auto stop = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = stop - start;
        return elapsed.count();
    };

    for (int i = 0; i < warmup; ++i) {
        (void) run_once(nullptr);
    }

    std::vector<double> totals(samples);
    for (int sample = 0; sample < samples; ++sample) {
        std::vector<double> latencies(kBurstJobs);
        totals[sample] = run_once(&latencies);
        all_latencies.insert(
            all_latencies.end(), latencies.begin(), latencies.end());
    }

    double worst_error = 0.0;
    for (int job = 0; job < kBurstJobs; ++job) {
        for (int j = 0; j < kSchedulerSize; ++j) {
            worst_error = std::max(
                worst_error,
                std::fabs(
                    static_cast<double>(job_outputs[job][j].re) -
                    references[job][j].re));
            worst_error = std::max(
                worst_error,
                std::fabs(
                    static_cast<double>(job_outputs[job][j].im) -
                    references[job][j].im));
        }
    }
    const double total_ms = median(totals);
    return QueueResult{
        total_ms,
        kBurstJobs * 1000.0 / total_ms,
        percentile(all_latencies, 0.50),
        percentile(all_latencies, 0.95),
        worst_error,
    };
}

struct OpenLoopResult {
    double achieved_rps;
    double p50_ms;
    double p95_ms;
    int max_queue_depth;
    double worst_error;
};

OpenLoopResult run_open_loop(
    std::vector<RequestState> & requests,
    int concurrency,
    int interval_us,
    const std::vector<std::vector<Complex>> & job_inputs,
    const std::vector<std::vector<Complex>> & references,
    int repeats) {
    std::vector<std::vector<Complex>> job_outputs(
        kOpenLoopJobs, std::vector<Complex>(kSchedulerSize));
    std::vector<double> totals(repeats);
    int max_queue_depth = 0;

    const auto run_once = [&](std::vector<double> & latencies) {
        for (int r = 0; r < concurrency; ++r) {
            CUDA_CHECK(cudaStreamSynchronize(requests[r].stream));
        }
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::chrono::steady_clock::time_point> arrivals(
            kOpenLoopJobs);
        for (int job = 0; job < kOpenLoopJobs; ++job) {
            arrivals[job] = start +
                std::chrono::microseconds(
                    static_cast<long long>(job) * interval_us);
        }
        std::deque<int> pending;
        std::vector<int> current_job(concurrency, -1);
        int next_job = 0;
        int completed = 0;

        const auto submit = [&](int slot, int job) {
            RequestState & request = requests[slot];
            std::memcpy(
                request.host_input,
                job_inputs[job].data(),
                sizeof(Complex) * kSchedulerSize);
            CUDA_CHECK(cudaMemcpyAsync(
                request.layers[0].x,
                request.host_input,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyHostToDevice,
                request.stream));
            CUDA_CHECK(cudaGraphLaunch(
                request.graph_exec, request.stream));
            CUDA_CHECK(cudaMemcpyAsync(
                request.host_output,
                request.layers.back().y,
                sizeof(Complex) * kSchedulerSize,
                cudaMemcpyDeviceToHost,
                request.stream));
            CUDA_CHECK(cudaEventRecord(
                request.done_event, request.stream));
            current_job[slot] = job;
        };

        while (completed < kOpenLoopJobs) {
            const auto now = std::chrono::steady_clock::now();
            bool progressed = false;
            while (next_job < kOpenLoopJobs && now >= arrivals[next_job]) {
                pending.push_back(next_job++);
                progressed = true;
            }
            for (int r = 0; r < concurrency; ++r) {
                if (current_job[r] < 0 && !pending.empty()) {
                    const int job = pending.front();
                    pending.pop_front();
                    submit(r, job);
                    progressed = true;
                }
            }
            max_queue_depth = std::max(
                max_queue_depth, static_cast<int>(pending.size()));
            for (int r = 0; r < concurrency; ++r) {
                if (current_job[r] < 0) {
                    continue;
                }
                const cudaError_t status =
                    cudaEventQuery(requests[r].done_event);
                if (status == cudaErrorNotReady) {
                    continue;
                }
                if (status != cudaSuccess) {
                    CUDA_CHECK(status);
                }
                const int job = current_job[r];
                const auto completion = std::chrono::steady_clock::now();
                const std::chrono::duration<double, std::milli> latency =
                    completion - arrivals[job];
                latencies[job] = latency.count();
                std::memcpy(
                    job_outputs[job].data(),
                    requests[r].host_output,
                    sizeof(Complex) * kSchedulerSize);
                current_job[r] = -1;
                ++completed;
                progressed = true;
            }
            if (!progressed) {
                if (next_job < kOpenLoopJobs) {
                    const auto delta = arrivals[next_job] - now;
                    if (delta > std::chrono::microseconds(20)) {
                        std::this_thread::sleep_for(
                            delta - std::chrono::microseconds(20));
                    } else {
                        std::this_thread::yield();
                    }
                } else {
                    std::this_thread::yield();
                }
            }
        }
        const auto stop = std::chrono::steady_clock::now();
        const std::chrono::duration<double, std::milli> elapsed = stop - start;
        return elapsed.count();
    };

    std::vector<double> all_latencies;
    all_latencies.reserve(
        static_cast<size_t>(kOpenLoopJobs) * repeats);
    for (int rep = 0; rep < repeats; ++rep) {
        std::vector<double> latencies(kOpenLoopJobs);
        totals[rep] = run_once(latencies);
        all_latencies.insert(
            all_latencies.end(), latencies.begin(), latencies.end());
    }

    double worst_error = 0.0;
    for (int job = 0; job < kOpenLoopJobs; ++job) {
        for (int j = 0; j < kSchedulerSize; ++j) {
            worst_error = std::max(
                worst_error,
                std::fabs(
                    static_cast<double>(job_outputs[job][j].re) -
                    references[job][j].re));
            worst_error = std::max(
                worst_error,
                std::fabs(
                    static_cast<double>(job_outputs[job][j].im) -
                    references[job][j].im));
        }
    }
    return OpenLoopResult{
        kOpenLoopJobs * 1000.0 / median(totals),
        percentile(all_latencies, 0.50),
        percentile(all_latencies, 0.95),
        max_queue_depth,
        worst_error,
    };
}

bool run_scheduler_experiment(int max_requests, int warmup, int samples) {
    ModelWeights model = build_model_weights();
    std::vector<RequestState> requests(max_requests);
    for (int i = 0; i < max_requests; ++i) {
        allocate_request(model, i, requests[i]);
    }

    for (int i = 0; i < max_requests; ++i) {
        RequestState & request = requests[i];
        const std::vector<Complex> input = phase_lab::build_synthetic_input(
            kSchedulerSize, request.input_seed);
        std::memcpy(
            request.host_input,
            input.data(),
            sizeof(Complex) * kSchedulerSize);
        CUDA_CHECK(cudaMemcpyAsync(
            request.layers[0].x,
            request.host_input,
            sizeof(Complex) * kSchedulerSize,
            cudaMemcpyHostToDevice,
            request.stream));
        CUDA_CHECK(cudaStreamSynchronize(request.stream));

        CUDA_CHECK(cudaStreamBeginCapture(
            request.stream, cudaStreamCaptureModeThreadLocal));
        launch_request(model, request, request.stream);
        CUDA_CHECK(cudaStreamEndCapture(request.stream, &request.graph));
        CUDA_CHECK(cudaGraphInstantiate(
            &request.graph_exec, request.graph, 0));
    }

    cudaStream_t coordinator = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(
        &coordinator, cudaStreamNonBlocking));

    double worst_graph_error = 0.0;
    bool graph_pass = true;
    bool io_pass = true;
    std::vector<std::vector<Complex>> eager_outputs(max_requests);
    for (int i = 0; i < max_requests; ++i) {
        RequestState & request = requests[i];
        launch_request(model, request, request.stream);
        CUDA_CHECK(cudaStreamSynchronize(request.stream));
        std::vector<Complex> & eager = eager_outputs[i];
        eager.resize(kSchedulerSize);
        CUDA_CHECK(cudaMemcpy(
            eager.data(),
            request.layers.back().y,
            sizeof(Complex) * kSchedulerSize,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaGraphLaunch(request.graph_exec, request.stream));
        CUDA_CHECK(cudaStreamSynchronize(request.stream));
        std::vector<Complex> graph_output(kSchedulerSize);
        CUDA_CHECK(cudaMemcpy(
            graph_output.data(),
            request.layers.back().y,
            sizeof(Complex) * kSchedulerSize,
            cudaMemcpyDeviceToHost));
        const ErrorReport error = compare_outputs(eager, graph_output);
        worst_graph_error = std::max(worst_graph_error, error.max_abs);
        graph_pass = graph_pass &&
            (error.max_abs <= 1.0e-3 ||
             error.max_relative_to_peak <= 2.0e-4);
    }

    submit_io_batch(requests, max_requests, true, coordinator);
    double worst_io_error = 0.0;
    for (int i = 0; i < max_requests; ++i) {
        const Complex * actual = requests[i].host_output;
        double max_abs = 0.0;
        for (int j = 0; j < kSchedulerSize; ++j) {
            max_abs = std::max(
                max_abs,
                std::fabs(
                    static_cast<double>(actual[j].re) -
                    eager_outputs[i][j].re));
            max_abs = std::max(
                max_abs,
                std::fabs(
                    static_cast<double>(actual[j].im) -
                    eager_outputs[i][j].im));
        }
        worst_io_error = std::max(worst_io_error, max_abs);
        io_pass = io_pass && max_abs <= 1.0e-3;
    }

    std::vector<std::vector<Complex>> job_inputs(kBurstJobs);
    std::vector<std::vector<Complex>> references(
        kBurstJobs, std::vector<Complex>(kSchedulerSize));
    for (int job = 0; job < kBurstJobs; ++job) {
        job_inputs[job] = phase_lab::build_synthetic_input(
            kSchedulerSize, 0x70261219u + static_cast<uint32_t>(job) * 0x9e3779b9u);
        CUDA_CHECK(cudaMemcpy(
            requests[0].layers[0].x,
            job_inputs[job].data(),
            sizeof(Complex) * kSchedulerSize,
            cudaMemcpyHostToDevice));
        launch_request(model, requests[0], requests[0].stream);
        CUDA_CHECK(cudaStreamSynchronize(requests[0].stream));
        CUDA_CHECK(cudaMemcpy(
            references[job].data(),
            requests[0].layers.back().y,
            sizeof(Complex) * kSchedulerSize,
            cudaMemcpyDeviceToHost));
    }

    size_t graph_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(
        requests[0].graph, nullptr, &graph_nodes));
    const size_t activation_bytes =
        static_cast<size_t>(max_requests) * kSchedulerLayers *
        (static_cast<size_t>(kSchedulerSize) * 2 +
         static_cast<size_t>(kSchedulerSize) * 4) *
        sizeof(Complex);

    std::printf("phase-code shared-weight request scheduler lab\n");
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
    std::printf(
        "gpu=%s cc=%d.%d sms=%d\n",
        props.name,
        props.major,
        props.minor,
        props.multiProcessorCount);
    std::printf(
        "model layers=%d shape=%dx%d packed_weights=%.2fMiB request_buffers=%.2fMiB\n",
        kSchedulerLayers,
        kSchedulerSize,
        kSchedulerSize,
        static_cast<double>(model.packed_bytes) / (1024.0 * 1024.0),
        static_cast<double>(activation_bytes) / (1024.0 * 1024.0));
    std::printf(
        "scheduler shared_weights=1 max_requests=%d per_request_graphs=1 graph_nodes=%zu\n",
        max_requests,
        graph_nodes);
    std::printf(
        "verify graph_vs_eager requests=%d worst_max_abs=%.9g status=%s\n",
        max_requests,
        worst_graph_error,
        graph_pass ? "PASS" : "FAIL");
    std::printf(
        "verify pinned_io_pipeline requests=%d worst_max_abs=%.9g status=%s\n",
        max_requests,
        worst_io_error,
        io_pass ? "PASS" : "FAIL");
    std::printf(
        "requests  sequential_ms  concurrent_ms  seq_req_per_s  conc_req_per_s  speedup\n");

    for (int count : {1, 2, 4, 8}) {
        if (count > max_requests) {
            continue;
        }
        const double sequential_ms = measure_batch(
            requests, count, false, coordinator, warmup, samples);
        const double concurrent_ms = measure_batch(
            requests, count, true, coordinator, warmup, samples);
        const double sequential_rps = count * 1000.0 / sequential_ms;
        const double concurrent_rps = count * 1000.0 / concurrent_ms;
        std::printf(
            "%8d %14.4f %14.4f %14.1f %15.1f %8.3fx\n",
            count,
            sequential_ms,
            concurrent_ms,
            sequential_rps,
            concurrent_rps,
            sequential_ms / concurrent_ms);
    }

    std::printf(
        "burst_queue: jobs=%d per-job graph + pinned H2D/D2H, bounded slots\n",
        kBurstJobs);
    std::printf(
        "concurrency  total_ms  req_per_s  p50_latency_ms  p95_latency_ms  speedup  worst_error\n");
    double baseline_total_ms = 0.0;
    bool queue_pass = true;
    for (int concurrency : {1, 2, 4, 8}) {
        if (concurrency > max_requests) {
            continue;
        }
        const QueueResult result = run_burst_queue(
            requests,
            concurrency,
            job_inputs,
            references,
            std::min(warmup, 3),
            std::min(samples, 10));
        if (concurrency == 1) {
            baseline_total_ms = result.total_ms;
        }
        queue_pass = queue_pass && result.worst_error <= 1.0e-3;
        std::printf(
            "%11d %9.4f %10.1f %15.4f %15.4f %8.3fx %13.6g\n",
            concurrency,
            result.total_ms,
            result.throughput_rps,
            result.p50_ms,
            result.p95_ms,
            baseline_total_ms / result.total_ms,
            result.worst_error);
    }
    std::printf(
        "verify burst_queue jobs=%d status=%s\n",
        kBurstJobs,
        queue_pass ? "PASS" : "FAIL");

    std::vector<std::vector<Complex>> open_inputs(kOpenLoopJobs);
    std::vector<std::vector<Complex>> open_references(
        kOpenLoopJobs, std::vector<Complex>(kSchedulerSize));
    for (int job = 0; job < kOpenLoopJobs; ++job) {
        open_inputs[job] = phase_lab::build_synthetic_input(
            kSchedulerSize, 0x11261219u + static_cast<uint32_t>(job) * 0x9e3779b9u);
        CUDA_CHECK(cudaMemcpy(
            requests[0].layers[0].x,
            open_inputs[job].data(),
            sizeof(Complex) * kSchedulerSize,
            cudaMemcpyHostToDevice));
        launch_request(model, requests[0], requests[0].stream);
        CUDA_CHECK(cudaStreamSynchronize(requests[0].stream));
        CUDA_CHECK(cudaMemcpy(
            open_references[job].data(),
            requests[0].layers.back().y,
            sizeof(Complex) * kSchedulerSize,
            cudaMemcpyDeviceToHost));
    }

    std::printf(
        "open_loop: jobs=%d continuous fixed-arrival in-process scheduler\n",
        kOpenLoopJobs);
    bool open_loop_pass = true;
    std::printf(
        "load_sweep concurrency=%d\n",
        std::min(max_requests, 8));
    std::printf(
        "offered_req_s  achieved_req_s  p50_latency_ms  p95_latency_ms  max_queue  worst_error\n");
    for (int interval_us : {100, 50, 35, 30}) {
        const int concurrency = std::min(max_requests, 8);
        const OpenLoopResult result = run_open_loop(
            requests,
            concurrency,
            interval_us,
            open_inputs,
            open_references,
            3);
        open_loop_pass = open_loop_pass && result.worst_error <= 1.0e-3;
        std::printf(
            "%13.1f %15.1f %15.4f %15.4f %10d %13.6g\n",
            1000000.0 / interval_us,
            result.achieved_rps,
            result.p50_ms,
            result.p95_ms,
            result.max_queue_depth,
            result.worst_error);
    }
    std::printf(
        "concurrency_sweep offered_req_s=20000 interval_us=50\n");
    std::printf(
        "concurrency  achieved_req_s  p50_latency_ms  p95_latency_ms  max_queue  worst_error\n");
    for (int concurrency : {1, 2, 4, 8}) {
        if (concurrency > max_requests) {
            continue;
        }
        const OpenLoopResult result = run_open_loop(
            requests,
            concurrency,
            50,
            open_inputs,
            open_references,
            3);
        open_loop_pass = open_loop_pass && result.worst_error <= 1.0e-3;
        std::printf(
            "%11d %15.1f %15.4f %15.4f %10d %13.6g\n",
            concurrency,
            result.achieved_rps,
            result.p50_ms,
            result.p95_ms,
            result.max_queue_depth,
            result.worst_error);
    }
    std::printf(
        "verify open_loop jobs=%d status=%s\n",
        kOpenLoopJobs,
        open_loop_pass ? "PASS" : "FAIL");

    std::printf(
        "pinned_io_batch: H2D + graph + D2H per request\n");
    std::printf(
        "requests  sequential_ms  concurrent_ms  seq_req_per_s  conc_req_per_s  speedup\n");
    for (int count : {1, 2, 4, 8}) {
        if (count > max_requests) {
            continue;
        }
        const double sequential_ms = measure_io_batch(
            requests, count, false, coordinator, warmup, samples);
        const double concurrent_ms = measure_io_batch(
            requests, count, true, coordinator, warmup, samples);
        const double sequential_rps = count * 1000.0 / sequential_ms;
        const double concurrent_rps = count * 1000.0 / concurrent_ms;
        std::printf(
            "%8d %14.4f %14.4f %14.1f %15.1f %8.3fx\n",
            count,
            sequential_ms,
            concurrent_ms,
            sequential_rps,
            concurrent_rps,
            sequential_ms / concurrent_ms);
    }

    CUDA_CHECK(cudaStreamDestroy(coordinator));
    for (RequestState & request : requests) {
        free_request(request);
    }
    free_model_weights(model);
    return graph_pass && io_pass && queue_pass && open_loop_pass;
}

void print_scheduler_usage(const char * argv0) {
    std::fprintf(
        stderr,
        "usage: %s [--max-requests N] [--warmup N] [--samples N]\n",
        argv0);
}

}  // namespace

int main(int argc, char ** argv) {
    int max_requests = kMaxRequests;
    int warmup = 10;
    int samples = 30;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) {
            print_scheduler_usage(argv[0]);
            return 2;
        }
        const std::string arg = argv[i];
        const int value = std::atoi(argv[i + 1]);
        if (arg == "--max-requests") {
            max_requests = value;
        } else if (arg == "--warmup") {
            warmup = value;
        } else if (arg == "--samples") {
            samples = value;
        } else {
            print_scheduler_usage(argv[0]);
            return 2;
        }
    }
    if (max_requests < 1 || max_requests > kMaxRequests ||
        warmup < 0 || samples <= 0) {
        print_scheduler_usage(argv[0]);
        return 2;
    }

    try {
        return run_scheduler_experiment(max_requests, warmup, samples) ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
