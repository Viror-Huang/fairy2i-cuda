# 中文简历写法

以下内容可直接放进简历项目经历。独立实验数字由 `make evidence` 从 H20 原始日志
重新解析，并由 CI 校验；RTX 4090 优化与 H20 移植/验证均为本人工作，其中
RTX 4090 数字是本人原私有协作阶段的历史结果。
与原始简历逐条对应及可复现边界见
[`claim-status.md`](claim-status.md)。

## 推荐版（4 行）

> **Fairy2i：基于 llama.cpp/ggml 的低比特复数线性算子 CUDA 优化**
>
> 个人二次开发（基于 Fairy2i 原始实现）｜CUDA C++ / SPMMA / CUDA Graph / H20 sm90 / RTX 4090
>
> - 在私有 `llama.cpp/ggml` 协作仓库完成二次开发：适配 `y = Ux + W·conj(x)`
>   两阶段相位码复数层，覆盖 `tile64_v3`、GQA/FFN 与 32/64 层加载；实现
>   `codes4/scale_params4` 离线预打包，消除首次 forward 约 `7.45 GiB` runtime pack，
>   并修复重复加载导致的显存翻倍与 decode 回归。
> - 完成 prefill 的 K3 SPMMA、row4-pair、tile/cache layout 同卡 A/B，以及 decode 的
>   split-K + compact/reduce 与 CUDA Graph pack 旁路；RTX 4090 上
>   `pp512 = 1937.86 ± 26.12 t/s`（较约 `1200-1300 t/s` 提升约 60%），
>   `tg256 = 79.17 ± 0.11 t/s`；完成 H20 `sm_90` 编译/回归、公开 7B QAT 对齐和
>   非 8 对齐 token 数值验证。
> - 独立实现相位码 GEMV CUDA Lab：完成 12 种内核/调优变体与双精度 CPU oracle
>   校验（最大误差 `<= 9.01e-4`），通过 row2 复用、四路 ILP、`float4` 加载与
>   split-K 2/4 实现 shape-aware dispatch，H20 上较 row-per-thread 基线加速
>   `1.66x-9.91x`；完成 occupancy/ILP/spill A/B，最终内核 `ptxas` 无 spill。
> - 实现多层 CUDA Graph Runtime 与共享权重并发 Scheduler：H20 上 Graph replay
>   经 Nsight Systems 确认由 8 次 `cudaLaunchKernel` 降为 1 次
>   `cudaGraphLaunch`（`1.111x / 1.019x`）；8 请求 pinned I/O 达 `30.6k req/s`
>   （`2.028x`）；64-job burst p95 从 `3.89 ms` 降至 `1.89 ms`；全部
>   Graph/I/O/队列输出与 eager 一致。

## 极简版（3 行）

> - 在 `llama.cpp/ggml` 中二次开发 Fairy2i 2-bit 复数线性算子，完成离线
>   `codes4` 预打包、K3 SPMMA prefill、split-K decode 与 CUDA Graph 旁路；
>   RTX 4090 `pp512 = 1937.86 ± 26.12 t/s`（约 +60%），并通过 H20 `sm_90`
>   回归与公开 QAT 数值对齐。
> - 独立实现 12 变体相位码 GEMV CUDA Lab，完成 CPU oracle、shape-aware dispatch、
>   occupancy/ILP/spill 与 split-K A/B；H20 上相对自身基线加速 `1.66x-9.91x`，
>   最终内核无 spill。
> - 实现多层 CUDA Graph Runtime 与共享权重并发 Scheduler；8 请求 pinned I/O
>   达 `30.6k req/s`，64-job burst p95 `1.89 ms`，Graph/I/O/队列输出均与 eager 一致。

## 使用边界

- 写“个人二次开发”，不要写“提出 Fairy2i”或“独立发明算法”。
- RTX 4090 与原 H20 `llama.cpp` 结果分开写，不能把历史 `1937.86 t/s` 写成 H20 成绩。
- `1.66x-9.91x` 必须理解为相对本实验 row-per-thread 基线的合成 GEMV 微基准。
- 不写“完整推理服务”：当前 Runtime/Scheduler 原型没有 tokenizer、GGUF loader、
  KV cache、网络负载发生器或生产级 paged scheduler。
- NCU 硬件计数器在共享 H20 上被 `ERR_NVGPUCTRPERM` 阻止，不引用虚构 profiling 数字。
