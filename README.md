# TierMoE-EXL3

**Running a 748B MoE Model (148 GiB EXL3 `2.25bpw`) at 19.3–23.6 tok/s on a Single 48 GB GPU + 30 GB Host RAM via Three-Tier Storage Scheduling**

**English** | **[简体中文](README_zh.md)**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Quantization-ExLlamaV3_(EXL3)-green.svg)](https://github.com/turboderp-org/exllamav3)

**TierMoE-EXL3** is a single-GPU Mixture-of-Experts (MoE) inference and serving engine built on top of [ExLlamaV3](https://github.com/turboderp-org/exllamav3). Instead of requiring 256–512 GB of server DRAM or multi-GPU clusters to serve ultra-large sparse MoE checkpoints, TierMoE-EXL3 orchestrates a **three-tier memory hierarchy**—**GDDR6X VRAM (L1)**, a **Pure-Pinned Exclusive Victim-Cache Host RAM pool (L2)**, and a **4KB-aligned `O_DIRECT` NVMe binary store (L3)**—to serve a **748B-parameter MoE model (`DeepSeek-V4.1-Flash-1017`, EXL3 `2.25bpw`, `148 GiB` on disk)** on **1× 48 GB RTX 4090 + 20–40 GB Host RAM** with up to **500K context length**.

> **Transparency on Scope & Hardware:** All measurements use a single **48 GB modded RTX 4090** (`51.53 GB` usable VRAM, PCIe 4.0 x16), **20–40 GB** pinned host RAM budget (`25.4–46.3 GiB` measured MaxRSS), a local PCIe NVMe SSD, `batch_size=1` single-stream inference, and ExLlamaV3 quantization. See [Limitations & Roadmap](#limitations--roadmap) for 24 GB GPU and multi-concurrency considerations.

---

## 1. Before vs. After: Conventional 4-GPU / 350 GB Deployment & Unmodified ExLlamaV3 vs. TierMoE-EXL3

A full `DeepSeek-V4.1-Flash-1017` EXL3 checkpoint totals **`~313–351 GB`** (`110–148 GiB` quantized MoE weights + `202.8 GB` `ngram_embedding.safetensors`). Standard full-residency deployment therefore requires **4× 48 GB GPUs (`168 GB` VRAM, TP=4)** plus **`200–350+ GB` host RAM** (or `300–512 GB` server DRAM for CPU-offload engines). When squeezed onto a single 48 GB GPU without TierMoE (`ngram_ram=False`), unmodified ExLlamaV3 NVMe offloading stalls at `4.6–7.4 tok/s`.

| Deployment / Engine | GPUs (VRAM) | Quant | Host RAM (MaxRSS) | Sustained Decode | Peak Decode | 500K Prefill | Comparison |
|---|---:|---:|---:|---:|---:|---:|---|
| **Standard Full-Residency Deployment** (TP=4 + In-RAM n-gram) | **4× 48 GB** (`168 GB`) | 1.68–2.25bpw | **300–350+ GB** | *(full-VRAM TP4)* | — | — | **4× GPUs, ~10× RAM** |
| **Standard 4-GPU VRAM-Only Deployment** (`ngram_ram=False`, TP=4) | **4× 48 GB** (`168 GB`) | 1.68bpw | ~32–64 GB | *(full-VRAM TP4)* | — | — | **4× GPUs (`168 GB` VRAM)** |
| **Unmodified Single-GPU ExLlamaV3** (`NoMTP`, NVMe) | 1× 48 GB (`37.3 GB`) | 1.68bpw | `7.2 GiB` | 4.58–6.29 tok/s | — | — | 1.0× single-GPU baseline |
| **Unmodified Single-GPU ExLlamaV3** (`MTP3`, NVMe) | 1× 48 GB (`41.5 GB`) | 1.68bpw | `7.3 GiB` | 5.62–7.44 tok/s | — | — | 1.0× single-GPU MTP baseline |
| Earlier Lossless VRAM-LRU (`MTP3`, 120Q Hard) | 1× 48 GB (`46.0 GB`) | 1.68bpw | `10.4 GiB` | 6.33 tok/s | — | — | 1.0× |
| Earlier Exact 500K Baseline (No Scan-Bypass) | 1× 48 GB (`47.9 GB`) | 1.68bpw | `92.8 GiB` | 12.44–13.83 tok/s | — | 36.0 tok/s | 1.0× (500K prefill) |
| Earlier Hybrid-L2 Pageable+Pinned (`MTP3`) | 1× 48 GB (`46.4 GB`) | 2.25bpw | 112 GB (`118.9 GiB`) | 15.14 tok/s | — | — | 2.0–2.7× |
| **TierMoE Track A — Strictly Lossless (`MTP3`)** | **1× 48 GB (`46.6 GB`)** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **18.16 tok/s** | **28.00 tok/s** | **126.0 tok/s** | **4× fewer GPUs · 2.4–3.2× dec · 3.5× 500K** |
| **TierMoE Track A — Strictly Lossless (`MTP6 dyn`)** | **1× 48 GB (`48.1 GB`)** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **19.30 tok/s** | **25.68 tok/s** | **126.0 tok/s** | **4× fewer GPUs · 2.6–3.4× dec · 3.5× 500K** |
| **TierMoE Track B — NVMe-Only Tail (`τ=0.15`, `MTP6 dyn`)** | **1× 48 GB (`48.1 GB`)** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **23.64 tok/s** | **30.73 tok/s** | **126.0 tok/s** | **4× fewer GPUs · 3.2–4.2× dec · 3.5× 500K** |

> Compared to conventional **4× 48 GB GPU (`168 GB` VRAM) + `300–350 GB` RAM** deployments, TierMoE-EXL3 cuts GPU count by **75% (`4× → 1×`)** and host RAM by **~10× (`350 GB → 35.2 GiB` MaxRSS, with on-demand disk n-gram)** while upgrading to the higher-precision **`2.25bpw` (`148 GiB`)** checkpoint—delivering **`2.6×–3.4×` faster strictly lossless decode** (`3.2×–4.2×` with Track B `τ=0.15`) than unmodified single-GPU ExLlamaV3, **`3.5×` faster 500K prefill** (`126.0` vs. `36.0 tok/s`), and **`+20%` higher speed at `3.37×` less RAM** than the 112 GB pageable-L2 baseline.

---

## 2. Problem-Solving & Reasoning Accuracy Benchmarks

### 2.1 Competition Math — Full 30-Question `MATH-500 Lv4–5` (`12` Lv4 + `18` Lv5)

| System & Mode | Quant | Host RAM (MaxRSS) | Total Score | Lv4 | Lv5 | Truncated | Sustained Decode | NVMe Skip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-L2 Baseline (`chat`, max 4096) | 1.68bpw | `92.5 GiB` | 26/30 (86.7%) | 12/12 | 14/18 | 4 | 22.27 tok/s | 0.00% |
| Hybrid-L2 Baseline (`think`, max 6144) | 1.68bpw | `92.6 GiB` | 27/30 (90.0%) | 12/12 | 15/18 | 3 | 19.85 tok/s | 0.00% |
| Hybrid-L2 Baseline (`chat`, max 4096) | 2.25bpw | `118.8 GiB` | 26/30 (86.7%) | 11/12 | 15/18 | 2 | 14.82 tok/s | 0.00% |
| Hybrid-L2 Baseline (`think`, max 6144) | 2.25bpw | `118.9 GiB` | 28/30 (93.3%) | 12/12 | 16/18 | 1 | 15.14 tok/s | 0.00% |
| **TierMoE Track A — Lossless (`think`, 30 GB RAM)** | **2.25bpw** | **`35.2 GiB`** | **30/30 (100.0%)**\* | **12/12** | **18/18** | 1\* | **18.16 tok/s** (`28.0` peak) | **0.00%** |
| **TierMoE Track B — `τ=0.15` (`think`, 30 GB RAM)** | **2.25bpw** | **`35.3 GiB`** | **30/30 (100.0%)** | **12/12** | **18/18** | **0** | **21.65 tok/s** (`28.7` peak) | **2.71%** |

*\*1 problem hit `max_new_tokens=6144` after already emitting the verified final boxed answer. Across the 20 GB / 30 GB / 40 GB RAM scaling sweep (12Q Lv4–5), both Track A (`τ=0.0`) and Track B (`τ=0.15`) scored **12/12 (100.0%)** at every RAM budget; across the 6Q Lv5 MTP3–MTP7 sweep, all 10 configurations scored **6/6 (100.0%)**.*

### 2.2 Long-Context Scaling & Attribution (`4K → 500K → 1M` Tokens on Single 48 GB RTX 4090)

**A. Strictly Lossless `2.25bpw` Context Scaling (`30 GB` RAM, Q4 KV, Prefill Scan-Bypass):**

| Context Length | Prefill Throughput | Decode Throughput | Peak VRAM | Host MaxRSS | Multi-Hop CoT (16Q) | Notes |
|---:|---:|---:|---:|---:|---:|---|
| **`4K`** (`4,135` tok) | 97.7–110.3 tok/s | 13.24–15.27 tok/s | 46.93 GB | 35.20 GiB | **16/16 (100.0%)** (`v5.2`) | `chain 4/4, amend 4/4, cmp 4/4, exc 4/4` |
| **`8K`** (`8,231` tok) | **146.1 tok/s** (`157.0` @ 40G) | **15.91 tok/s** (`20.28` @ 40G) | 47.08 GB | 35.29 GiB | — | Scan-Bypass active |
| **`32K`** (`32,807` tok) | **164.0 tok/s** (`167.9` @ 40G) | **16.87 tok/s** | 47.11 GB | 35.42 GiB | — | Scan-Bypass active |
| **`500K`** (`500,039` tok, Track A) | **126.0 tok/s** (`3.5×` vs. `36.0` baseline) | **11.67 tok/s** | **46.00 GB** | **35.82 GiB** | **9/16 (56.2%)** | Exact parity w/ `92.8 GiB` baseline; `20.18 TB` DMA |
| **`500K`** (`500,039` tok, Track B `τ=0.15`) | 126.0 tok/s (shared KV) | **17.02 tok/s** | 46.00 GB | 35.82 GiB | 8/16 (50.0%) | `+45.8%` faster decode @ 500K |

**B. Extreme `100K → 1,000,000` (1M) Token Retrieval, Attribution & LongBench v2 (`1.68bpw`, 1× 48 GB RTX 4090):**

| Benchmark / Ablation | Context Length | Accuracy / Score | Prefill | Decode | Peak VRAM | MaxRSS | Key Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| **Multi-Needle Exact Retrieval** (3 depths) | **`100K`** | **3/3 (100.0%)** | 308.3 tok/s | 18.96 tok/s | 46.65 GB | 4.71 GiB | 100% exact across all depths |
| **Multi-Needle Exact Retrieval** (3 depths) | **`250K`** | **3/3 (100.0%)** | 309.6 tok/s | 12.54 tok/s | 47.09 GB | 5.13 GiB | 100% exact across all depths |
| **Multi-Needle Exact Retrieval** (3 depths) | **`500K`** | **3/3 (100.0%)** | 299.6 tok/s | 27.22 tok/s | 47.87 GB | 6.21 GiB | 100% exact across all depths |
| **Multi-Needle Exact Retrieval** (3 depths) | **`1,000,000` (1M)** | **3/3 (100.0%)** | **290.2 tok/s** | **24.30 tok/s** | **49.43 GB** | **7.17 GiB** | **1M context on 1× 48 GB GPU** |
| **Multi-Hop CoT Dossier** (Q4 KV vs FP16 KV) | `500K` | **7/16 (Q4) = 7/16 (FP16)** | 280.4 / 258.9 | 41.6 / 38.7 | 48.0 / 43.8 GB | 82.9 / 48.5 GiB | **Q4 KV has 0% loss vs FP16 KV** |
| **Multi-Hop CoT Dossier** (1M Q4 KV) | **`1,000,000` (1M)** | **7/16 (43.8%)** | 279.3 tok/s | 33.28 tok/s | 49.44 GB | 45.97 GiB | CoT holds up to 1M tokens |
| **LongBench v2** (8 real-world docs) | `68.6K–174.6K` | **3/8 (37.5%)** | avg 140.1 tok/s | — | 47.38 GB | 15.28 GiB | Real multi-doc academic/financial QA |
| **120Q Hard Benchmark** (MMLU-Pro+MATH+HE) | short | **83/120 (69.2%)** | — | 6.33 tok/s | 45.98 GB | 10.44 GiB | MMLU 40/60, MATH 21/30, HE 22/30 (PPL `2.4326`) |

Full tables and per-stage latency profiling are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md).

---

## 3. System Architecture

```mermaid
flowchart LR
    NVMe["L3: Local NVMe SSD\nexperts_packed_4k.bin\n(145.9 GB, 4KB-aligned)"]
    Stg["Double-Buffered Demand Staging\n(178 MB 4KB-aligned Pinned Host RAM)\nEvent-Synced Ping-Pong"]
    L2["L2: Pure-Pinned Exclusive Victim Cache\n(20–40 GB CUDA pin_memory)\nInvariant: VRAM ∩ L2 = ∅\nO(1) Per-Layer LRU"]
    Bounce["GDDR6X Double-Buffered\nBounce Slots (Decode / Prefill)"]
    L1["L1: GDDR6X VRAM Hot Expert Pool\n(35.5–36.5 GB, W-LFU Eviction)\n~89–90% Decode Hit Rate"]
    Compute["ExLlamaV3 EXL3 Kernels\n+ MTP6 Speculative Verification\n+ Q4 Quantized KV Cache"]

    NVMe -->|"Single O_DIRECT preadv()\n6.22–6.26 GB/s (0 Page Cache, 0 memcpy)"| Stg
    Stg -->|"Async PCIe H2D (copy_stream)"| Bounce
    L2 -->|"Zero-Copy Async PCIe H2D"| Bounce
    Bounce --> Compute
    L1 -->|"Direct In-VRAM Execution"| Compute
    L1 -->|"Async Eviction D2H\n(dedicated demote_stream)"| L2
    Bounce -.->|"W-LFU Promotion\n(Decode only; bypassed in Prefill)"| L1
```

### Core Technical Innovations

1. **One-Shot 4KB-Aligned Direct-to-Pinned NVMe Store (`tiermoe/pack.py`, `tiermoe/lowram_store.py`)**:
   - Repacks all `40 × 384 = 15,360` EXL3 experts offline into exact VRAM-slab byte order with 4KB alignment (`experts_packed_4k.bin`).
   - Every cold NVMe miss executes a **single `O_DIRECT` `os.preadv()` directly into a 4KB-aligned CUDA page-locked (`pin_memory=True`) host buffer**, eliminating Linux OS Page Cache thrashing and eliminating intermediate CPU scatter-gather copies.
   - Raises 1-thread / 8-thread NVMe read throughput from `2.75 / 4.6 GB/s` (safetensors scatter) to **`5.20 / 6.26 GB/s`** (`1.83 ms/expert`), bit-exact verified (`32/32`).
2. **Pure-Pinned Exclusive Victim-Cache L2 (`VRAM ∩ L2 = ∅`)**:
   - Unlike inclusive host caches that duplicate the hottest ~85 experts already resident in VRAM, L2 operates strictly as an **exclusive victim cache**: experts enter L2 *only* upon async GPU eviction via a dedicated `demote_stream`, and are popped from L2 upon promotion back to VRAM.
   - Under a `30 GB` budget, L2 captures **64.5–70.0%** of all VRAM misses (`96.2–97.8%` combined VRAM+L2 hit rate).
3. **W-LFU VRAM Replacement + Prefill Scan-Bypass (`tiermoe/engine.py`)**:
   - Decode hot pool uses **Windowed-LFU (W-LFU)** eviction to preserve recurrent routing attractors while adapting across topic shifts.
   - During long-context Prefill (`4K–500K` tokens), **Prefill Scan-Bypass** streams non-resident experts through temporary GDDR6X ping-pong bounce slots without polluting L1 or L2, sustaining **`167.9 tok/s` at 32K** and **`126.0 tok/s` at 500K**.
4. **MTP Speculative Decoding as an I/O Bandwidth Multiplier**:
   - Multi-Token Prediction (`num_draft_tokens=6`, `dynamic_draft_tokens=True`) verifies `~4.4–5.4` tokens per MoE layer pass, amortizing PCIe DMA and NVMe cold misses across multiple verified tokens in one micro-batch.
5. **Optional Track-B NVMe-Only Tail Expert Pruning (`τ = 0.15`)**:
   - Strictly disabled by default (`nvme_skip_tau = 0.0`, 100% bit-exact lossless).
   - When enabled (`τ = 0.15`), skips **only** extreme-tail router assignments (`w < 0.15`) that **miss both VRAM and L2**, while never skipping VRAM/L2 hits, never dropping below `min_keep = 4` experts/token, and strictly protecting the first 6 and last 5 layers—skipping just `2.66%` of total assignments while cutting NVMe read volume by **`37.6%`** (`+22.5%` decode speed, `30/30` MATH-500).
6. **Production OpenAI-Compatible API (`tiermoe/server.py`)**:
   - Streaming SSE & non-streaming `/v1/chat/completions` and `/v1/completions`, native `<think>...</think>` splitting into `reasoning_content` + `content`, multi-turn KV prefix reuse, live `/health` telemetry, and graceful `SIGTERM`/`SIGINT` pinned-memory teardown.

---

## 4. Key Negative Results (What Did *Not* Work)

| Experiment | Outcome | Root Cause |
|---|---|---|
| **Blind Layer `L → L+1` Lookahead Prefetch** | **`-23.6%`** decode (`10.47 → 8.00 tok/s`), VRAM hit `-5.1%` | Cross-layer cold-miss recall is only `52.8–59.0%`; speculative NVMe reads saturate drive queue depth and starve demand fetches. |
| **Over-Allocating VRAM (`38.0 GB` expert pool → `49.64 GB` peak) + Pure LRU** | **`-60.2%`** decode (`19.30 → 7.68 tok/s`) | Approaching the physical `51.53 GB` ceiling triggers PyTorch CUDA caching allocator defragmentation stalls; leaving `~3.5–4.5 GB` headroom eliminates stalls completely. |
| **Large Pageable L2 (`112 GB` RAM / `118.9 GiB` RSS)** | **`-16.6%` to `-21.5%`** slower than `30 GB` Pure-Pinned L2 | OS Page Cache contention and pageable-to-pinned double copies bottleneck PCIe DMA despite holding 3.4× more RAM. |

---

## 5. Quickstart

### 1. Installation

```bash
git clone https://github.com/turboderp-org/exllamav3
pip install -e exllamav3

git clone https://github.com/awpwzhao/TierMoE-EXL3.git
cd TierMoE-EXL3
pip install -e .
```

### 2. One-Time 4KB-Aligned Packing & Bit-Exact Verification

```bash
tiermoe-pack \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw \
  --workers 8 \
  --verify-samples 32
```

### 3. Launch the OpenAI-Compatible API Server

**Strictly Lossless Mode (Track A, `0%` skip — default):**
```bash
tiermoe-serve \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw \
  --host 0.0.0.0 --port 5000 \
  --vram-expert-gb 35.5 \
  --ram-gb 30.0 \
  --max-context 131072 \
  --num-draft-tokens 6 \
  --nvme-skip-tau 0.0
```

**High-Throughput Near-Lossless Mode (Track B, `τ=0.15`, `~2.7%` NVMe-only skip):**
```bash
tiermoe-serve \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw \
  --vram-expert-gb 35.5 --ram-gb 30.0 \
  --max-context 131072 --num-draft-tokens 6 \
  --nvme-skip-tau 0.15
```

### 4. Query via Python OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5000/v1", api_key="sk-local")

resp = client.chat.completions.create(
    model="deepseek-v4.1-flash-2.25bpw",
    messages=[{"role": "user", "content": "Solve 3x + 7 = 28 step by step."}],
    temperature=0.6,
    max_tokens=2048,
    extra_body={"enable_thinking": True},
)
print("Reasoning:", resp.choices[0].message.reasoning_content)
print("Answer:", resp.choices[0].message.content)
```

### 5. Reproducible Throughput Benchmark

```bash
python benchmarks/bench_throughput.py \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw \
  --vram-expert-gb 35.5 --ram-gb 30.0 \
  --taus 0.0,0.15 --drafts 3,6 --profile-stages \
  --out results_local.json
```

---

## 6. Repository Layout

```text
TierMoE-EXL3/
├── README.md                # English documentation
├── README_zh.md             # 简体中文文档
├── tiermoe/
│   ├── __init__.py          # Public API (TierMoEEngine, TierMoEConfig, DirectPinnedStore)
│   ├── expert_index.py      # Base EXL3 safetensors expert tensor indexer
│   ├── pinned_l2_index.py   # Slab byte-layout descriptor & multi-threaded I/O base
│   ├── lowram_store.py      # Pure-Pinned Exclusive Victim-Cache L2 + O_DIRECT preadv + Demand Staging
│   ├── engine.py            # W-LFU VRAM pool, double-buffered bounce, demote_stream, Scan-Bypass, Track A/B
│   ├── pack.py              # CLI: 4KB-aligned offline expert packer & bit-exact O_DIRECT verifier
│   └── server.py            # CLI: OpenAI-compatible FastAPI server with SSE, <think> split, /health telemetry
├── benchmarks/
│   ├── bench_throughput.py  # Reproducible throughput & MTP / tau ablation harness
│   └── results/summary.json # Verified machine-readable benchmark summary
└── docs/
    ├── BENCHMARKS.md        # Complete experimental tables, accuracy, profiling, negative results
    ├── TECHNICAL_REPORT.md  # Full English technical report (Markdown)
    └── paper/main.tex       # LaTeX source ready for Zenodo DOI / arXiv cs.DC & cs.LG
```

---

## Limitations & Roadmap

- **GPU VRAM Floor**: The headline `19–24 tok/s` numbers assume `~35–36.5 GB` of VRAM for the hot expert pool (`48 GB` GPU). On a standard `24 GB` RTX 4090, the VRAM expert budget shrinks to `~11–12 GB` (~28–31 experts/layer), shifting more traffic to L2/NVMe; tuning `--vram-expert-gb 11.0 --ram-gb 40.0` still runs losslessly at lower decode throughput.
- **Single-Stream Serving (`batch_size = 1`)**: Targets personal workstation / single-tenant serving with multi-turn KV prefix reuse. Multi-tenant continuous batching (`batch_size > 1`) with cross-request expert coalescing is future work.
- **Linux `O_DIRECT`**: Zero-copy direct NVMe reads rely on Linux `O_DIRECT` + `os.preadv()`. On filesystems or OSes without `O_DIRECT`, the store falls back to standard `pread`.

---

## Technical Report & Citation

- Full English Technical Report (PDF): [docs/paper/main.pdf](docs/paper/main.pdf)
- Full English Technical Report (Markdown): [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- Full Benchmarks & Accuracy Study: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- LaTeX Paper Source (Zenodo / arXiv ready): [docs/paper/main.tex](docs/paper/main.tex)

```bibtex
@misc{zhao2026tiermoe,
  title  = {TierMoE-EXL3: Single-GPU 748B MoE Inference under 30 GB Host RAM via Direct-to-Pinned NVMe Storage and Exclusive Victim Caching},
  author = {Zhao, Pengwei and Zhang, Yefan and Sun, Shengzhenzhi and Zhao, Weipeng and Chen, Bin and Chen, Zhuo and Li, Yang and Peng, Wenchao and Zhang, Qicheng and Fan, Xiaobin},
  year   = {2026},
  note   = {Technical Report and Open-Source Release, Tianjin University, https://github.com/awpwzhao/TierMoE-EXL3}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE). Built on top of [ExLlamaV3](https://github.com/turboderp-org/exllamav3).
