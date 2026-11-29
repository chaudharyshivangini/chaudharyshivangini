# Shivangini Chaudhary

**ML Systems & GPU Inference Engineer** — LLM serving optimization, GPU roofline profiling (`MBU`/`MFU`), quantization (`FP8`/`NVFP4`), CUDA Graphs, and serving unit economics (`$/1M Goodput`).

---

### Featured Project

#### [`vllm-blackwell-inference-bench`](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench)
Production-oriented end-to-end **vLLM** benchmarking, roofline profiling, and controlled single-variable optimization suite validated on live hardware across **4 NVIDIA GPU generations** — **96 GB RTX PRO 6000 Blackwell (`SM120`)**, **A100-SXM4-80GB (`SM80`)**, **L4 24 GB (`SM89`)**, and **T4 16 GB (`SM75`)**.

- **Technical Report:** [Empirical Roofline & Serving Economics Across 4 NVIDIA GPU Generations](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/docs/TECHNICAL_REPORT_4_GPU_GENERATIONS.md)
- **Hardware Benchmark Ledger:** [5 Verified Live-GPU Runs & Post-Mortems](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/README.md)

---

### Selected Live-Hardware Results (`vLLM 0.34` · `PyTorch 2.14` · `CUDA 13.0`)

| Hardware (`Arch`) | Model | Optimization / Study | Measured Outcome |
| --- | --- | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (`SM120`) | `Qwen2.5-32B` | `BF16` → `FP8 Eager` → `FP8 CUDA Graphs` + Open-Loop Poisson | **`0% → 100%` SLO Goodput** (`47.3 → 25.2 ms` TPOT, **86.5% MBU**), **`+84.5%`** tok/s, **`+9.0%`** pure CUDA Graphs gain (`-8.3%` cost), exact **Little's Law** (`15.5` pred vs `15.2` obs over 332 reqs) |
| **RTX PRO 6000 Blackwell 96 GB** (`SM120`) | `Qwen2.5-14B` | `BF16` → `Chunked Prefill` → `APC` → `FP8 Weights+KV` (`C=1..128`) | **`7,221.7 tok/s`** (`+81.9%`, 100% SLO), rescued **`99.8%` KV thrashing → `52.7%`** (`+226.2%` tok/s), **`15.0×` RAG speedup** (`45.6×` TTFT, `36.0×` KV reduction), **`-59.5%` ITL p99** |
| **NVIDIA L4 24 GB** (`SM89`) | `Qwen2.5-3B` | `BF16` → `FP8 Weights+KV` (`C=1..24`) | **`1,154.9 tok/s`** (`+51.2%`, **80.0% MBU**), **`$0.19 / 1M Goodput`** — **24% cheaper** than BF16 A100 under identical latency SLOs |
| **A100-SXM4-80GB** (`SM80`) | `Qwen2.5-7B` | `BF16` Concurrency Roofline (`C=1..32`) | **`2,458.4 tok/s`** (**`25.4×`** batch scaling, **73.2% MBU**); isolated & eliminated `262.6s` FlashInfer JIT cold-start tax |
| **Tesla T4 16 GB** (`SM75`) | `Qwen2.5-3B` | `Chunked Prefill` + Copy-on-Write `APC` (`C=1..16`) | **`23.9×` faster TTFT**, **`+675.4%` RAG tok/s**, **`10.7×` KV reduction** (`97.7%` APC hit rate), **`-52.3%` ITL p99** |

---

### Core Technical Focus

- **Inference Engines & Runtime:** `vLLM`, PagedAttention, Continuous Batching, Chunked Prefill, Automatic Prefix Caching, CUDA Graphs
- **Hardware & Performance Engineering:** Roofline Analysis (`MBU`/`MFU`, Critical Batch Size $B^*$), Quantization (`FP8_E4M3`, `NVFP4`), Queueing Theory (Open-Loop Poisson, Little's Law $L = \lambda W$)
- **Tooling & Verification:** Python (`asyncio`, `httpx`, `pytest`), PyTorch, CUDA / Triton, Prometheus Telemetry, Automated E2E Quantization & SLO Gates

---

### Active Research & Next Publications
- **Blackwell `SM120` Quantization Pareto:** `BF16` vs. `FP8` vs. native `NVFP4` accuracy (`lm-eval`) vs. Goodput cost frontier + `torch.profiler` / `nsys` kernel timelines.
- **Custom Triton Inference Kernels:** Bandwidth-bound fused RMSNorm, RoPE, and FlashDecoding benchmarks against PyTorch eager and `torch.compile`.
