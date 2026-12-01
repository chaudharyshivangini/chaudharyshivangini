# Shivangini Chaudhary

### **Staff ML Systems & Inference Infrastructure Engineer**

I engineer high-throughput distributed ML platforms and first-principles LLM serving systems focused on turning raw GPU FLOPs and memory bandwidth into **SLO-compliant Goodput (`$/1M tokens`)** without silent output degradation.

**Background:** 8+ years engineering multi-cloud distributed ML/data platforms (`AWS / GCP / Azure / OCI`), high-throughput streaming pipelines, model lifecycle governance (`MLflow`, canary/blue-green rollouts), and `99.9%` SLO observability. All repositories below are **independent open-source personal engineering projects**.

---

## Flagship Inference Systems Portfolio (4-Pillar Full-Stack Architecture)

```text
  [ Client Traffic ]
          │
          ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. kv-aware-llm-router       │ Distributed Prefix-Aware Control     │
  │    SHA-256 Prefix Affinity   │ Plane, KV-Pressure Overflow Shedding │
  └───────────────┬──────────────┴──────────────────────────────────────┘
                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 2. vllm-blackwell-inference-bench │ 5 Live Runs Across 4 NVIDIA GPU │
  │    Roofline · FP8 · CUDA Graphs   │ Generations (SM120/80/89/75)    │
  └───────────────┬───────────────────┴─────────────────────────────────┘
                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 3. triton-llm-kernels        │ Fused OpenAI Triton GPU Kernels      │
  │    RMSNorm · RoPE · Softmax  │ SwiGLU · 2.04x Analytical HBM Saving │
  └───────────────┬──────────────┴──────────────────────────────────────┘
                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 4. inference-drift-guard     │ OpenAI-Compatible Reverse Proxy,     │
  │    Adaptive Tune-In + HMM    │ EMA Velocity/Acceleration & CI Gate  │
  └─────────────────────────────────────────────────────────────────────┘
```

### 1. [`vllm-blackwell-inference-bench`](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench) — *Serving Engine, Roofline & Unit Economics*
Empirically validated across **5 live hardware runs on 4 NVIDIA GPU generations** (**Blackwell 96 GB `SM120`**, **A100-SXM4-80GB `SM80`**, **L4 24 GB `SM89`**, **T4 16 GB `SM75`**) — zero simulated data:
- **Blackwell 96 GB (`Qwen2.5-32B`, Run 005):** Native FP8 weights + FP8 KV-cache rescued 32B SLO Goodput from **`0% → 100%`** (`47.3 → 25.2 ms` TPOT, **`+84.5%`** to `1,650 tok/s`, **`4.4×`** lower KV usage, **`86.5% MBU`**); **CUDA Graph replay** added **`+9.0%` throughput / `-8.3%` serving cost** over `--enforce-eager`; open-loop Poisson arrival testing validated **Little's Law (`L = λW`)** at **`15.5` predicted vs. `15.2` observed** across `332` requests (`λ = 10 req/s`, `82 ms` TTFT p99).
- **Blackwell 96 GB (`Qwen2.5-14B`, Run 004):** Surged `balanced_chat` **`+81.9%`** to **`7,221.7 tok/s`** (`85.6% MBU`, `100%` SLO, `4.9×` lower `$/1M` goodput); cured **`99.8% → 52.7%`** KV-cache preemption thrashing (`+226.2%` / `3.26×` tok/s, `0` preemptions); achieved **`15.0×` RAG throughput** (`+1,403%`, `45.6×` faster TTFT, `36.0×` lower KV via `97.6%` APC + FP8) and cut streaming stalls (**ITL p99**) by **`-59.5%`** via Chunked Prefill.
- **Cross-GPU Economics & Root-Cause Debugging (Runs 001–003):** Proved **FP8 L4 (`$0.19/1M` goodput tok)** beats **BF16 A100 (`$0.25/1M`)** by **`24%`** on SLO unit cost; diagnosed & eliminated a **`262.6s` FlashInfer JIT cold-start stall** (`FLASH_ATTN` fix); backed by 4-layer E2E quantization correctness gates & a published **[4-Generation Empirical Technical Report](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/docs/TECHNICAL_REPORT_4_GPU_GENERATIONS.md)**.

### 2. [`kv-aware-llm-router`](https://github.com/chaudharyshivangini/kv-aware-llm-router) — *Distributed Serving Control Plane*
Production-pattern prefix-aware L7 router engineered to maximize multi-replica KV-cache reuse while preventing hot-replica preemption collapse:
- **Core Mechanisms:** 16-token chained SHA-256 prefix fingerprinting, bounded `LRU + TTL` multi-replica affinity index, sub-second vLLM Prometheus telemetry scraping, hard KV-pressure overflow shedding, and a 3-state circuit breaker.
- **Controlled 4-Worker PagedAttention HTTP Simulator Benchmarks** *(transparently measured on an interactive 4-worker HTTP simulator, not live multi-node GPUs)*: **`8.7×` faster median TTFT** & **`+55.0 pts` Goodput** on multi-tenant RAG workloads; **`-99.4%` KV preemptions (`165 → 1`)** & **`85×` faster p99 TTFT** under 80% hot-tenant skew.

### 3. [`triton-llm-kernels`](https://github.com/chaudharyshivangini/triton-llm-kernels) — *Custom GPU Kernels & Kernel Fusion (OpenAI Triton)*
Fused **OpenAI Triton** kernels eliminating memory-bandwidth HBM round-trips across the Transformer glue ops between cuBLAS/CUTLASS GEMMs:
- **4 Production Kernels:** **Fused Residual-Add + RMSNorm**, **Single-Launch GQA NeoX RoPE (`Q+K`)**, **Tiled Online Safe Softmax** (FlashAttention `(m_i, l_i)` recurrence + causal upper-triangle skip), and **Autotuned Fused SwiGLU (`SiLU · Up`)** — all with `tl.int64` indexing, boundary masking, and FP32 accumulation.
- **First-Principles Roofline & Verification:** Exact analytical HBM traffic engine (`1,003.0 MB → 491.3 MB`, **`2.04×`** combined HBM reduction on `Qwen2.5-32B` BF16), `38` CPU + CUDA numerical parity tests (`20` CPU passing + `18` CUDA Triton parity tests), and a 1-click GPU `do_bench` notebook (`PyTorch Eager` vs. `torch.compile` vs. `Triton`).

### 4. [`inference-drift-guard`](https://github.com/chaudharyshivangini/inference-drift-guard) — *Continuous Inference Drift Proxy & CI Quality Gate*
Full-stack self-serving drift engine catching silent output regressions across checkpoint swaps, quantization shifts (`BF16 → FP8/AWQ/GPTQ`), and serving upgrades:
- **Control Plane & Proxy:** OpenAI-compatible reverse proxy (`+0.4 ms` P50 / `2.3 ms` P99 overhead at `1,420+ req/s` under `10%` watching) supporting `vLLM`, `SGLang`, `TensorRT-LLM`, `TGI`, and `LiteLLM`, backed by a FastAPI + SQLite API, React + TypeScript observability dashboard, Docker Compose, and **`77/77` passing tests**.
- **Detection & CI Gating:** **Adaptive Tune-In sampling (`10% → 100%`)** triggered by ArgoCD/Kubernetes/CI config webhooks or upstream `system_fingerprint` shifts; **EMA Drift Velocity & Acceleration Detector** (smoothed 1st/2nd differences + Z-score attribution) + **H3 Bayesian HMM** separating `config_attributed_drift` vs. `silent_upstream_drift`; multi-signal semantic, JSON Schema, tool-call, and LLM-as-a-Judge evaluators with automated **`--fail-on-drift`** CI gates.

---

## Selected Live-Hardware Results (`vllm-blackwell-inference-bench`)

| Run | NVIDIA GPU Architecture | Model | Optimization Studied | Measured Headline Result | Roofline & Systems Validation | Report |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **005** | **RTX PRO 6000 Blackwell 96 GB** (`SM120`) | `Qwen2.5-32B` | `BF16` → `FP8 Eager` → `FP8 CUDA Graphs` + Open-Loop Poisson | **`+84.5%` tok/s (`1,650 tok/s`)** · **`0% → 100%` SLO Goodput** · **`+9.0%` CUDA Graphs** | **`86.5% MBU`** (`47.3→25.2 ms` TPOT); `4.4×` less KV; **Little's Law `15.5` pred vs `15.2` obs** (`λ=10 req/s`, `82 ms` TTFT p99) | [Run 005](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/runs/2026-11-29_g4_blackwell_96gb_32b_cudagraphs_poisson.md) |
| **004** | **RTX PRO 6000 Blackwell 96 GB** (`SM120`) | `Qwen2.5-14B` | `BF16` → `Chunked Prefill` → `APC` → `FP8 Weights+KV` (`C=1..128`) | **`7,221.7 tok/s`** (`+81.9%`, `100%` SLO) · **`15.0×` RAG (`+1,403%`)** | **`85.6% MBU`**; cured **`99.8% → 52.7%`** KV thrashing (`+226.2%` tok/s, `0` preemptions); `45.6×` TTFT & `36.0×` less KV; `-59.5%` ITL p99 | [Run 004](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/runs/2026-11-29_g4_blackwell_96gb_14b_roofline.md) |
| **003** | **Tesla T4 16 GB** (`SM75`) | `Qwen2.5-3B` | `FP16` → `Chunked Prefill` → `APC` (`C=1..16`) | **`23.9×` faster TTFT** (`32.2s→1.35s`) · **`+675.4%` RAG tok/s** | **`97.7%` APC hit rate** (`10.7×` less KV via Copy-on-Write); Chunked Prefill cut **ITL p99 `-52.3%`** (`2.55s→1.22s`) | [Run 003](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/runs/2026-11-29_t4_16gb_prefix_caching_chunked_prefill.md) |
| **002** | **NVIDIA L4 24 GB** (`SM89`) | `Qwen2.5-3B` | `BF16` → `FP8 Weights+KV` (`C=1..24`) | **`1,154.9 tok/s`** (`+51.2%`) · **`$0.19 / 1M Goodput`** | **`80.0% MBU`** (`25.8→16.6 ms` TPOT); halved KV peak (`0.9%→0.4%`); **`24%` cheaper/1M tok than A100 BF16** under SLO | [Run 002](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/runs/2026-11-28_l4_24gb_fp8_ablation.md) |
| **001** | **A100-SXM4-80GB** (`SM80`) | `Qwen2.5-7B` | `BF16` Baseline Concurrency Sweep (`C=1..32`) | **`2,458.4 tok/s`** (`25.4×` scaling, **`$0.25 / 1M`**) | **`73.2% MBU`** (`10.2 ms` C=1 TPOT), `12.0%` MFU (`C=32`); diagnosed & eliminated **`262.6s` FlashInfer JIT cold-start stall** | [Run 001](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/runs/2026-11-28_a100_sxm4_80gb_baseline.md) |

---

## Core Technical Focus

- **Inference & GPU Serving:** `vLLM`, OpenAI Triton Kernel Fusion (`RMSNorm`, `GQA RoPE`, `Online Softmax`, `SwiGLU`), PagedAttention, FP8 Weights & KV-Cache, CUDA Graphs, Automatic Prefix Caching (APC), Chunked Prefill, KV-Aware Routing, Attention Backend Selection & Cold-Start Profiling
- **Performance & Reliability:** Roofline Analysis (`MBU / MFU` & critical batch size $B^*$), Open-Loop Poisson Queueing / Little's Law ($L = \lambda W$), SLO Goodput Economics (`$/1M` tokens), EMA Drift Velocity/Acceleration & Bayesian HMM Drift Attribution, Prometheus, Grafana, Datadog, `99.9%` SLOs
- **Distributed Infra & Languages:** Python (`asyncio`, `FastAPI`, `PyTorch`), SQL, Bash, TypeScript/React · Kubernetes (`EKS / GKE / AKS / OCI`), Docker, Apache Kafka, Airflow, MLflow, Weights & Biases, Terraform, Helm, ArgoCD

---

**[LinkedIn](https://www.linkedin.com/in/shivanginichaudhary)** · **[4-Generation Technical Report](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/docs/TECHNICAL_REPORT_4_GPU_GENERATIONS.md)** · **[Live Hardware Benchmark Ledger](https://github.com/chaudharyshivangini/vllm-blackwell-inference-bench/blob/main/benchmarks/README.md)**
