# Shivangini Chaudhary

**ML Systems & GPU Inference Engineer** — LLM serving optimization, GPU roofline profiling (`MBU`/`MFU`), quantization (`FP8`/`NVFP4`), KV-cache-aware distributed routing, CUDA Graphs, and serving unit economics (`$/1M Goodput`).

---

### Featured Systems Repositories

#### 1. [`vllm-blackwell-inference-bench`](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench) — *Serving Engine, Roofline & Quantization*
Production-oriented end-to-end **vLLM** benchmarking, roofline profiling, and controlled single-variable optimization suite validated on live hardware across **4 NVIDIA GPU generations** — **96 GB RTX PRO 6000 Blackwell (`SM120`)**, **A100-SXM4-80GB (`SM80`)**, **L4 24 GB (`SM89`)**, and **T4 16 GB (`SM75`)** — including bimodal `sharegpt_bursty` traces, multi-trial 95% bootstrap CIs, open-loop Poisson Little's Law validation, and ready-to-run **Lab 3** (`NVFP4` vs. `FP8`/`BF16` `lm-eval` Pareto + `torch.profiler` kernel breakdown).
- **Technical Report:** [Empirical Roofline & Serving Economics Across 4 NVIDIA GPU Generations](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/docs/TECHNICAL_REPORT_4_GPU_GENERATIONS.md)
- **Hardware Ledger:** [5 Verified Live-GPU Runs & Post-Mortems](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/README.md)

#### 2. [`kv-aware-llm-router`](https://github.com/chaudharyshivangini/kv-aware-llm-router) — *Distributed Serving Control Plane*
OpenAI-compatible async SSE inference router for multi-replica **vLLM** clusters combining **16-token chained SHA-256 prefix fingerprinting**, bounded LRU+TTL multi-replica affinity tracking, sub-second Prometheus `vllm:*` KV-cache/queue scraping, optimistic anti-herding reservations, **hard KV-pressure overflow shedding**, and 3-state circuit-breaking failover.
- **Controlled 4-Worker PagedAttention Cluster Benchmarks (Open-Loop Poisson):**
  - *Multi-Tenant Shared-Prefix RAG:* Cut median TTFT **`8.7×`** (`184.7 → 21.3 ms`) and lifted APC hit rate & SLO Goodput **`+55.0 pts`** (`32.5% → 87.5%`) vs. `round_robin`.
  - *80% Hot-Tenant Burst Skew:* Eliminated naive `prefix_hash`'s KV preemption storm (`165 → 1` preemptions, **`-99.4%`**), cut p99 TTFT **`85×`** (`22.3 s → 262.8 ms`), and delivered the highest SLO Goodput (**`86.0%`** vs. `10.0%` `prefix_hash` / `78.0%` `round_robin`).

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

- **Inference Engines & Distributed Serving:** `vLLM`, PagedAttention, Continuous Batching, Chunked Prefill, Automatic Prefix Caching, KV-Aware Routing, CUDA Graphs
- **Hardware & Performance Engineering:** Roofline Analysis (`MBU`/`MFU`, Critical Batch Size $B^*$), Quantization (`FP8_E4M3`, `NVFP4`), Queueing Theory (Open-Loop Poisson, Little's Law $L = \lambda W$)
- **Tooling & Verification:** Python (`FastAPI`, `asyncio`, `httpx`, `pytest`), PyTorch, CUDA / Triton, Prometheus Telemetry, Automated E2E Quality & SLO Gates
