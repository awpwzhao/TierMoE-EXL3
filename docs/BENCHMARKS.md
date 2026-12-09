# TierMoE-EXL3 Benchmarks & Ablation Study

All measurements below were collected on a single workstation/node configuration unless otherwise noted:

- **GPU**: 1× NVIDIA RTX 4090 (48 GB modded VRAM, `51.53 GB` usable, PCIe 4.0 x16)
- **Host RAM Budgets Tested**: `20 GB`, `30 GB`, `40 GB` Pure-Pinned Exclusive L2 (`25.4 / 35.2 / 46.3 GiB` MaxRSS)
- **Storage**: Local PCIe NVMe SSD (`experts_packed_4k.bin`, 4KB-aligned, Linux `O_DIRECT` `preadv`)
- **Model**: `DeepSeek-V4.1-Flash-1017` EXL3 `2.25bpw` (`748B` total parameters, `148 GiB` safetensors shards, `145.93 GB` packed MoE weights across `40` layers × `384` experts = `15,360` experts; layers `0–5`: `11.10 MB`/expert, layers `6–39`: `8.89 MB`/expert, avg `9.50 MB`/expert)
- **KV Cache**: Q4 quantized KV cache (`k_bits=4, v_bits=4`) with Multi-Token Prediction (MTP) speculative draft head

Machine-readable summary: [`benchmarks/results/summary.json`](../benchmarks/results/summary.json).

---

## 0. Before vs. After: Conventional 4-GPU / 350 GB Deployment & Unmodified ExLlamaV3 vs. TierMoE-EXL3

A full `DeepSeek-V4.1-Flash-1017` EXL3 checkpoint occupies **`~313–351 GB`** (`110–148 GiB` quantized MoE weights + `202.8 GB` `ngram_embedding.safetensors`), requiring **4× 48 GB GPUs (`168 GB` VRAM, TP=4)** and **`300–350+ GB` RAM** for conventional full-residency serving. TierMoE-EXL3 reduces GPU count by **75% (`4× → 1×`)** and host RAM by **~10× (`350 GB → 35.2 GiB`)** while accelerating single-GPU unmodified ExLlamaV3 by **`2.6×–4.2×`**.

| Deployment / Engine | GPUs (VRAM) | Quant | Host RAM (MaxRSS) | Sustained Decode | Peak Decode | 500K Prefill | Comparison |
|---|---:|---:|---:|---:|---:|---:|---|
| **Standard Full-Residency Deployment** (TP=4 + In-RAM n-gram) | **4× 48 GB** (`168 GB`) | 1.68–2.25bpw | **300–350+ GB** | *(full-VRAM TP4)* | — | — | **4× GPUs, ~10× RAM** |
| **Standard 4-GPU VRAM-Only** (`ngram_ram=False`, TP=4) | **4× 48 GB** (`168 GB`) | 1.68bpw | ~32–64 GB | *(full-VRAM TP4)* | — | — | **4× GPUs (`168 GB` VRAM)** |
| **Unmodified Single-GPU ExLlamaV3** (`NoMTP`, NVMe) | 1× 48 GB (`37.3 GB`) | 1.68bpw | `7.2 GiB` | 4.58–6.29 tok/s | — | — | 1.0× single-GPU baseline |
| **Unmodified Single-GPU ExLlamaV3** (`MTP3`, NVMe) | 1× 48 GB (`41.5 GB`) | 1.68bpw | `7.3 GiB` | 5.62–7.44 tok/s | — | — | 1.0× single-GPU MTP |
| Early Lossless VRAM-LRU (`MTP3`, 120Q Hard) | 1× 48 GB (`46.0 GB`) | 1.68bpw | `10.4 GiB` | 6.33 tok/s | — | — | 1.0× |
| Early 500K Lossless Baseline (No Scan-Bypass) | 1× 48 GB (`47.9 GB`) | 1.68bpw | `92.8 GiB` | 12.44–13.83 tok/s | — | 36.0 tok/s | 1.0× (500K prefill) |
| Early Hybrid-L2 Pageable+Pinned (`MTP3`) | 1× 48 GB (`46.4 GB`) | 2.25bpw | 112 GB (`118.9 GiB`) | 15.14 tok/s | — | — | 2.0–2.7× |
| **TierMoE Track A — Lossless (`MTP3`)** | **1× 48 GB (`46.6 GB`)** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **18.16 tok/s** | **28.00 tok/s** | **126.0 tok/s** | **4× fewer GPUs · 2.4–3.2× dec · 3.5× 500K** |
| **TierMoE Track A — Lossless (`MTP6 dyn`)** | **1× 48 GB (`48.1 GB`)** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **19.30 tok/s** | **25.68 tok/s** | **126.0 tok/s** | **4× fewer GPUs · 2.6–3.4× dec · 3.5× 500K** |
| **TierMoE Track B — `τ=0.15` (`MTP6 dyn`)** | **1× 48 GB (`48.1 GB`)** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **23.64 tok/s** | **30.73 tok/s** | **126.0 tok/s** | **4× fewer GPUs · 3.2–4.2× dec · 3.5× 500K** |

---

## 1. NVMe `O_DIRECT` 4KB-Aligned Packing Micro-Benchmark

| Storage Access Path | 1-Thread Bandwidth | 8-Thread Bandwidth | Latency / Expert (9.5 MB) | OS Page Cache Usage | Extra CPU Copy |
|---|---:|---:|---:|---:|---:|
| Safetensors `O_DIRECT` + NumPy Scatter | 2.75–2.83 GB/s | 4.60–4.90 GB/s | 3.30–3.40 ms | Zero | Yes (scatter-gather) |
| **4KB-Aligned `experts_packed_4k.bin` → Pinned `preadv`** | **4.70–5.20 GB/s** | **6.22–6.26 GB/s** | **1.83–2.02 ms** | **Zero** | **Zero** |

Bit-exact verification against source safetensors shards: **32/32 PASS**.

---

## 2. Host RAM Scaling Sweep (`20 GB` / `30 GB` / `40 GB`, v5.1, `35.0 GB` VRAM Expert Pool, `MTP3`, 12Q MATH-500 Lv4–5)

| Host L2 Budget | Measured MaxRSS | Peak VRAM | 32K Prefill (Scan-Bypass) | Track A (`τ=0.0`) Acc / Speed | Track B (`τ=0.12`) Acc / Speed / Skip | Track B (`τ=0.15`) Acc / Speed / Skip | L2 Miss-Capture (Track A → Track B) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **20 GB** | 25.43 GiB | 47.13 GB | 162.3 tok/s | 12/12 · **15.54 tok/s** | 12/12 · 18.32 tok/s (`1.94%`) | 12/12 · **20.56 tok/s** (`3.17%`) | 47.2% → 55.8% |
| **30 GB** | 35.43 GiB | 47.11 GB | 164.0 tok/s | 12/12 · **18.41 tok/s** | 11/12 · 20.82 tok/s (`1.45%`) | 12/12 · **22.11 tok/s** (`2.74%`) | 64.5% → 70.0% |
| **40 GB** | 46.21 GiB | 47.11 GB | 167.9 tok/s | 12/12 · **19.15 tok/s** | 11/12 · 22.12 tok/s (`1.03%`) | 12/12 · **23.62 tok/s** (`2.18%`) | 68.6% → 75.1% |

**Takeaway:** Moving from `20 GB → 30 GB` yields the sharpest knee (`+18.5%` lossless decode throughput, L2 miss capture jumps `+17.3 pp` from `47.2% → 64.5%`), making **30 GB** the practical sweet spot for workstation deployments.

---

## 3. Problem-Solving & Reasoning Accuracy Evaluation

### 3.1 Full 30-Question `MATH-500 Lv4–5` (`12` Lv4 + `18` Lv5, Chat vs. Think)

| System & Mode | Quant | Host RAM Budget | MaxRSS | Peak VRAM | Score (Lv4 / Lv5) | Truncated | Sustained Decode | Peak Decode | NVMe Skip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-L2 Baseline (`chat`, max 4096) | 1.68bpw | 86 GB | 92.45 GiB | 47.46 GB | 26/30 (12/12, 14/18) | 4 | 22.27 tok/s | — | 0.00% |
| Hybrid-L2 Baseline (`think`, max 6144) | 1.68bpw | 86 GB | 92.63 GiB | 47.46 GB | 27/30 (12/12, 15/18) | 3 | 19.85 tok/s | — | 0.00% |
| Hybrid-L2 Baseline (`chat`, max 4096) | 2.25bpw | 112 GB | 118.83 GiB | 46.41 GB | 26/30 (11/12, 15/18) | 2 | 14.82 tok/s | — | 0.00% |
| Hybrid-L2 Baseline (`think`, max 6144) | 2.25bpw | 112 GB | 118.87 GiB | 46.42 GB | 28/30 (12/12, 16/18) | 1 | 15.14 tok/s | — | 0.00% |
| **TierMoE v5.3/v5.4 Track A (Lossless, `think`)** | **2.25bpw** | **30 GB** | **35.24 GiB** | **46.59 GB** | **30/30 (12/12, 18/18)** | 1\* | **18.16 tok/s** | **28.00 tok/s** | **0.00%** |
| **TierMoE v5.3/v5.4 Track B (`τ=0.15`, `think`)** | **2.25bpw** | **30 GB** | **35.26 GiB** | **46.59 GB** | **30/30 (12/12, 18/18)** | **0** | **21.65 tok/s** | **28.70 tok/s** | **2.71%** |

*\*1 problem hit `max_new_tokens=6144` after already outputting the correct boxed final answer.*

### 3.2 Multi-Hop Document Reasoning & Broad General Reasoning Reference

| Benchmark Suite | Context | System | Accuracy / Score | Speed |
|---|---:|---|---:|---:|
| **4K Multi-Hop CoT Dossier (16Q)** | `4,135` tok | TierMoE `2.25bpw` Track A Lossless (20/30/40 GB RAM) | **16/16 (100.0%)** (`chain 4/4, amend 4/4, cmp 4/4, exc 4/4`) | `13.8–15.3 tok/s` |
| **500K Multi-Hop CoT Dossier (16Q)** | `500,039` tok | Early `1.68bpw` Exact Baseline (`92.8 GiB` RSS) | 9/16 (56.2%) (`exc 4/4, chain 3/4, cmp 2/4, amend 0/4`) | `36.0 tok/s` prefill |
| **500K Multi-Hop CoT Dossier (16Q)** | `500,039` tok | **TierMoE `2.25bpw` Track A Lossless (`35.8 GiB` RSS)** | **9/16 (56.2%)** *(exact parity at 2.6× less RAM)* | **`126.0 tok/s`** prefill (`3.5×` faster) |
| **120Q Hard Benchmark** (MMLU-Pro + MATH + HumanEval) | short | Early `1.68bpw` Lossless Baseline (`PPL=2.4326`, `100%` top-1) | **83/120 (69.2%)** (`MMLU-Pro 40/60, MATH 21/30, HumanEval 22/30`) | `6.33 tok/s` |

---

## 4. MTP Speculative Decoding Sweep & Stage-Level Profiling (`v5.4`, `30 GB` RAM, `36.5 GB` VRAM Expert Pool, 6Q MATH-500 Lv5)

| Config | `τ` | Draft `K` | Dynamic | Score | Sustained | Peak | MTP Accept | VRAM Hit | Skip | NVMe Read | Peak VRAM | MaxRSS |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trackA_mtp3` | 0.00 | 3 | No | 6/6 | 18.18 tok/s | 21.65 | 77.79% | 89.30% | 0.00% | 691.5 GB | 48.05 GB | 35.10 GiB |
| `trackA_mtp4` | 0.00 | 4 | No | 6/6 | 19.07 tok/s | 25.57 | 76.19% | 89.38% | 0.00% | 717.0 GB | 48.07 GB | 35.11 GiB |
| `trackA_mtp5` | 0.00 | 5 | No | 6/6 | 18.87 tok/s | 23.33 | 72.38% | 89.74% | 0.00% | 776.5 GB | 48.07 GB | 35.15 GiB |
| `trackA_mtp6` | 0.00 | 6 | No | 6/6 | 19.05 tok/s | 25.68 | 73.97% | 89.37% | 0.00% | 718.6 GB | 48.07 GB | 35.19 GiB |
| `trackA_mtp7` | 0.00 | 7 | No | 6/6 | 18.91 tok/s | 24.72 | 72.29% | 89.60% | 0.00% | 852.0 GB | 48.07 GB | 35.22 GiB |
| **`trackA_mtp6_dyn`** | **0.00** | **6** | **Yes** | **6/6** | **19.30 tok/s** | **24.11** | **72.13%** | **90.11%** | **0.00%** | **853.3 GB** | **48.07 GB** | **35.22 GiB** |
| `trackB_tau0.15_mtp3` | 0.15 | 3 | No | 6/6 | 21.74 tok/s | 26.21 | 74.86% | 88.87% | 2.57% | 548.2 GB | 48.07 GB | 35.23 GiB |
| **`trackB_tau0.15_mtp6_dyn`** | **0.15** | **6** | **Yes** | **6/6** | **23.64 tok/s** | **30.73** | **72.81%** | **89.22%** | **2.66%** | **532.2 GB** | **48.07 GB** | **35.22 GiB** |
| `trackB_tau0.18_mtp3` | 0.18 | 3 | No | 6/6 | 22.42 tok/s | 27.25 | 73.96% | 87.80% | 4.07% | 463.2 GB | 48.07 GB | 35.23 GiB |
| `trackB_tau0.18_mtp6_dyn` | 0.18 | 6 | Yes | 6/6 | 23.82 tok/s | 28.88 | 73.14% | 87.52% | 4.15% | 453.3 GB | 48.07 GB | 35.23 GiB |

### Stage-Level Latency Breakdown (`trackA_mtp6_dyn` vs `trackB_tau0.15_mtp6_dyn`)

| MoE Offload Stage | `trackA_mtp6_dyn` (`τ=0.0`) | Share | `trackB_tau0.15_mtp6_dyn` (`τ=0.15`) | Share | Reduction |
|---|---:|---:|---:|---:|---:|
| **`fetch` (NVMe `O_DIRECT` + L2 wait)** | 134.35 s | **68.3%** | 73.08 s | **64.2%** | **-45.6%** |
| **`promote` (VRAM W-LFU promote + async D2H demote)** | 38.02 s | 19.3% | 24.54 s | 21.6% | -35.5% |
| **`cold_exec` (Bounce-slot GEMM execution)** | 14.66 s | 7.5% | 9.58 s | 8.4% | -34.7% |
| **`dma` (PCIe H2D launch overhead)** | 9.07 s | 4.6% | 6.11 s | 5.4% | -32.6% |
| **`sel_sync` (Router D2H sync)** | 0.61 s | 0.3% | 0.52 s | 0.5% | -14.8% |

**Diagnostic insight:** Nearly **70%** of MoE offload overhead in lossless mode sits in synchronous NVMe cold-miss tail fetches (`fetch`), while `sel_sync` (`0.3%`) and `dma` launch (`4.6%`) are negligible. This explains both why `O_DIRECT` direct-to-pinned reads are decisive and why pruning just `2.66%` of NVMe-only tail misses cuts `fetch` time by **45.6%**.

---

## 5. Long-Context Scaling & Attribution (`4K → 500K → 1,000,000` Tokens on Single 48 GB RTX 4090)

### 5.1 Strictly Lossless `2.25bpw` Context Scaling (`30 GB` RAM, Q4 KV, Prefill Scan-Bypass)

| Context Length | Prefill | Decode | Peak VRAM | MaxRSS | Multi-Hop CoT (16Q) | Notes |
|---:|---:|---:|---:|---:|---:|---|
| `4K` (`4,135` tok) | 97.7–110.3 tok/s | 13.24–15.27 tok/s | 46.93 GB | 35.20 GiB | **16/16 (100.0%)** (`v5.2`) | `chain 4/4, amend 4/4, cmp 4/4, exc 4/4` |
| `8K` (`8,231` tok) | 146.1 tok/s (`157.0` @ 40G) | 15.91 tok/s (`20.28` @ 40G) | 47.08 GB | 35.29 GiB | — | Scan-Bypass preserves L1/L2 |
| `32K` (`32,807` tok) | 164.0 tok/s (`167.9` @ 40G) | 16.87 tok/s | 47.11 GB | 35.42 GiB | — | Scan-Bypass preserves L1/L2 |
| **`500K`** (`500,039` tok, Track A) | **`126.0 tok/s`** (`3.5×` vs `36.0`) | **`11.67 tok/s`** | **`46.00 GB`** | **`35.82 GiB`** | **`9/16 (56.2%)`** | `20.18 TB` DMA; `0.00%` skip; exact parity w/ `92.8 GiB` baseline |
| `500K` (`500,039` tok, Track B `τ=0.15`) | 126.0 tok/s (shared KV) | **`17.02 tok/s`** | 46.00 GB | 35.82 GiB | 8/16 (50.0%) | `+45.8%` faster decode @ 500K |

### 5.2 Extreme `100K → 1M` Multi-Needle Exact Retrieval, Q4 vs. FP16 KV Attribution & LongBench v2 (`1.68bpw`)

| Benchmark / Controlled Attribution | Length | Accuracy / Score | Prefill | Decode | Peak VRAM | MaxRSS | Takeaway |
|---|---:|---:|---:|---:|---:|---:|---|
| Multi-Needle Exact Retrieval (3 depths) | `100,000` | **3/3 (100.0%)** | 308.3 tok/s | 18.96 tok/s | 46.65 GB | 4.71 GiB | 100% exact |
| Multi-Needle Exact Retrieval (3 depths) | `250,000` | **3/3 (100.0%)** | 309.6 tok/s | 12.54 tok/s | 47.09 GB | 5.13 GiB | 100% exact |
| Multi-Needle Exact Retrieval (3 depths) | `500,000` | **3/3 (100.0%)** | 299.6 tok/s | 27.22 tok/s | 47.87 GB | 6.21 GiB | 100% exact |
| **Multi-Needle Exact Retrieval (3 depths)** | **`1,000,000`** | **3/3 (100.0%)** | **290.2 tok/s** | **24.30 tok/s** | **49.43 GB** | **7.17 GiB** | **1M exact retrieval on 1× 48 GB GPU** |
| 500K Attribution: `fast + No-CoT` (Q4 vs FP16 KV) | `500,000` | `0/16` (Q4) vs `1/16` (FP16) | 280.4 / 258.9 | 38.1 / 31.6 | 48.0 / 43.8 GB | 82.7 / 44.8 GiB | No-CoT fails regardless of KV precision |
| **500K Attribution: `fast + CoT` (Q4 vs FP16 KV)** | `500,000` | **`7/16` (Q4) = `7/16` (FP16)** | 280.4 / 258.9 | 41.6 / 38.7 | 48.0 / 43.8 GB | 82.9 / 48.5 GiB | **Q4 KV causes 0% accuracy loss vs FP16 KV** |
| **500K Attribution: `exact + CoT` vs `fast + CoT`** | `500,000` | **`9/16` (0% skip) vs `7/16` (16% skip)** | 36.0→126.0 / 280.4 | 11.7–13.8 / 41.6 | 46.0–47.9 GB | 35.8–92.8 GiB | Heavy skipping costs `-12.5 pp` at 500K |
| **1M Multi-Hop CoT Dossier (Q4 KV)** | **`1,000,000`** | **7/16 (43.8%)** | 279.3 tok/s | 33.28 tok/s | 49.44 GB | 45.97 GiB | Multi-hop reasoning holds to 1M tokens |
| **LongBench v2** (8 real documents) | `68.6K–174.6K` | **3/8 (37.5%)** | avg 140.1 tok/s | — | 47.38 GB | 15.28 GiB | Real multi-doc academic & financial QA |

---

## 6. Live Production Serving Trace (`40 GB` RAM, `35.5 GB` VRAM Expert Pool, `128K` Q4 KV, Strictly Lossless)

Observed across 33 consecutive live OpenAI API requests (`36,390` generated tokens, `0.00%` skip):

| Production Traffic Pattern | Prompt Tokens | Generated Tokens | TTFT | Decode Throughput |
|---|---:|---:|---:|---:|
| Short-context hot-cache peak (`req #11–#12`) | 332 | 54 | 1.92–1.98 s | **34.37–34.89 tok/s** |
| Short-context warm steady-state (`req #7–#14`) | 37–332 | 54–245 | 2.06–3.52 s | **18.50–26.71 tok/s** |
| 13K long-context × 8K long generation (`req #24–#28`, KV prefix hit) | 13,004 | 8,192 | 6.53–7.28 s | **16.12–17.41 tok/s** |
| 10.6K cold Prefill (`req #23`) | 10,636 | 1,205 | 90.31 s (`~118 tok/s`) | **13.72 tok/s** |

Telemetry after 33 requests: VRAM hit rate **`88.81%`** (`34.32%` of layers 100% in-VRAM), L2 hits `1,049,135` vs NVMe reads `368,225` (`~97%` combined VRAM+L2 hit rate), Peak VRAM `47.60 GB`, MaxRSS `47.25 GiB`.
