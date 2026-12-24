# Provenance and Boundaries

## Original Collaboration

The RTX 4090 optimization was my work in a private GitHub collaboration
repository. The H20 portability, regression, public-surrogate verification and
standalone lab were my later work. The original algorithm and upstream
implementation belong to their authors; both hardware stages below are my
secondary-development work.

The collaboration branch of record was `hym`, with the main optimization
commit:

```text
feat(fairy2i): offline codes4, prefill row4/K3, and TG decode optimizations
```

The commit touched CUDA kernel code, GGML/GGUF plumbing, model loading,
conversion scripts, regression tests, and a weekly report. It is useful as
private history, but the original repository is not redistributed in this
portfolio.

## What Is Not Included

- No private source tree, private collaboration history, or third-party
  repository checkout
- No model weights or conversion artifacts
- No private credentials, server paths containing secrets, or internal URLs
- No claim that the original private 32B QAT weights are publicly available
- No claim that RTX 4090 numbers were rerun on H20
- The standalone runtime and scheduler labs use synthetic fixed-shape stacks
  and are not presented as tokenizer, GGUF loader, KV-cache engine, network
  request queue, or paged production serving system
- Scheduler p50/p95 measurements cover finite in-process burst and fixed-arrival
  schedules, not a network load generator or production latency SLA

## Public Surrogate Models Used for Verification

The H20 verification used public models from the official PKU-DS-LAB
ecosystem:

- `PKULab1806/Fairy2i-W2`: public 7B QAT model used to verify end-to-end CUDA
  behavior against the official PyTorch QAT reference.
- `PKU-DS-LAB/FairyR1-32B`: public 32B checkpoint with compatible dimensions,
  used only for shape and throughput experiments after conversion.

The original internal `FairyDS1-32B-2bit-math` weights were not obtained. Any
statement about their exact numerical quality remains a historical private
result, not a public reproduction.

## Personal Scope Statement

This portfolio documents my personal secondary development across two stages:
RTX 4090 optimization in the original private collaboration, and later H20
portability, verification and independent CUDA lab/runtime/scheduling work. The
Fairy2i algorithm, original model, and original upstream project belong to
their respective authors.
