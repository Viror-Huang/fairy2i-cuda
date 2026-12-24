# 原简历主张与当前证据对照

结论：当前项目确实是沿着原简历的 Fairy2i 主线继续做，但证据分成三层：

1. **本人原私有协作工作**：原简历里的 `llama.cpp/ggml` 适配、离线打包、
   prefill/decode 优化和 RTX 4090 优化结果。
2. **本人后续 H20 复现/验证**：H20 `sm_90` 编译、公开模型回归、数值边界、
   公开代理模型性能。
3. **后来新增的扩展**：从零 CUDA Lab、多层 Graph Runtime、共享权重并发
   Scheduler、pinned I/O、burst/open-loop 尾延迟。

## 逐条对照

| 原简历 / 当前主张 | 来源 | 当前状态 | 面试时的准确说法 |
| --- | --- | --- | --- |
| 在 `llama.cpp/ggml` 适配 Fairy2i，编译、数值与 `llama-bench` 回归 | 原私有协作仓库优化提交；原简历 | 原提交内容已核对；H20 上已重新编译并跑回归；RTX 4090 原机器/私有模型未重跑 | “基于原 Fairy2i 实现做二次开发，负责 CUDA/runtime 适配和回归” |
| decode packed layout、scale reorder、split-K、Nsight profiling | 原私有提交与周报；原简历 | split-K 与寄存器/吞吐取舍在独立 Lab 中复现；原 NCU 原始报告未公开，当前 NCU 被 `ERR_NVGPUCTRPERM` 阻止；Nsight Systems API/kernel node 时间线已采集 | “做过 split-K/compact/reduce 和性能敏感性 A/B；有 Nsight Systems launch/node 证据，但不引用无法出示的 NCU 计数器指标” |
| prefill K3 SPMMA、row4-pair；RTX 4090 `pp512 1937.86`、`tg256 79.17` | 本人原私有协作项目周报；原简历 | 属于本人原协作阶段历史结果，本仓库不假装在 H20 重跑；目标 `2000/85` 未完全达到也明确保留 | “RTX 4090 是我在原协作阶段的优化结果，较约 1200-1300 提升约 60%；H20 是我后续的另一组移植/验证结果” |
| 离线 `codes4/scale_params4`，避免 Graph replay runtime pack | 原私有提交与 loader 分析；周报估算 | H20 公开 7B QAT 路径验证了转换与推理链路；`7.45 GiB` 是原周报估算值 | “离线预打包消除首次 forward 的 runtime pack，估算约 7.45 GiB” |
| H20 `sm_90` 编译/回归、公开 7B QAT 对齐、32B shape/perf | 当前仓库 H20 验证 | 可复现实验记录与原始表已保留；公开 7B QAT 只验证实现路径，不代表原私有 32B QAT 质量 | “做了跨架构移植和公开代理模型验证，不把它等同于私有 32B QAT 复现” |
| 12 变体相位码 GEMV CUDA Lab，`1.66x-9.91x` | 当前新增的独立实验 | H20 原始日志可复现；`make evidence` 和 CI 校验关键数字 | “相对本实验 row-per-thread 基线的合成 GEMV 微基准，不是端到端模型吞吐” |
| 多层 CUDA Graph Runtime、共享权重 Scheduler、pinned I/O、burst/open-loop p95 | 当前新增的系统层实验 | H20 结果可复现；Nsight Systems 确认 8 次 `cudaLaunchKernel`→1 次 `cudaGraphLaunch`；Graph/I/O/队列输出与 eager 误差为 0 | “固定形状的 in-process runtime/scheduler 原型；有 API/kernel node profiling 证据，不是完整推理服务” |

## 与原简历的关系

- **原简历第 1-4 项**对应原私有 Fairy2i 优化：这是项目的根，简历主体仍应
  围绕这部分写。
- **H20 验证**也是本人的后续工作，是对原项目的跨架构复查，不替代原 RTX 4090 结果。
- **CUDA Lab / Runtime / Scheduler**是后来新增的深度证明：把原项目中的
  phase-code、row reuse、split-K、CUDA Graph、权重生命周期和并发调度拆成
  可独立复现的实验，并展示负结果和取舍。
- 因此现在是“**原项目二次开发主线 + 独立可复现验证 + 系统层扩展**”，不是
  单纯复述原简历，也不是另起炉灶的无关项目。

## 一键核对

```bash
make verify
make evidence
```

`make evidence` 会同时解析历史 `llama-bench` 行、当前 H20 算子日志、runtime
日志和 scheduler 日志。
