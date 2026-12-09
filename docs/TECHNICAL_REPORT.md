# TierMoE-EXL3: Single-GPU 748B Mixture-of-Experts Inference under 30 GB Host RAM via Direct-to-Pinned NVMe Storage and Exclusive Victim Caching

**Technical Report (v1.0)**  
**Authors:** Pengwei Zhao$^{a}$, Yefan Zhang$^{a}$, Shengzhenzhi Sun$^{a}$, Weipeng Zhao$^{a}$, Bin Chen$^{a}$, Zhuo Chen$^{a}$, Yang Li$^{a}$, Wenchao Peng$^{a}$, Qicheng Zhang$^{a,b,c,*}$, Xiaobin Fan$^{a,b,c,*}$  
- $^{a}$ School of Chemical Engineering and Technology, State Key Laboratory of Chemical Engineering, International Joint Laboratory of Low-carbon Chemical Engineering of Ministry of Education, Tianjin University, Tianjin 300072, China  
- $^{b}$ Zhejiang Institute of Tianjin University, Shaoxing, Zhejiang 312300, China  
- $^{c}$ Haihe Laboratory of Sustainable Chemical Transformations, Tianjin 300192, China  
- $^{*}$ Corresponding authors: `zhangqicheng@tju.edu.cn`; `xiaobinfan@tju.edu.cn`

**Code & Reproducibility Artifacts:** `https://github.com/awpwzhao/TierMoE-EXL3`  
**License:** Apache-2.0

---

## Abstract

Serving frontier-scale sparse Mixture-of-Experts (MoE) language models (600B–750B+ parameters) locally typically demands either multi-GPU clusters or dual-socket servers with 256–512 GB of host DRAM to hold offloaded expert weights in memory. On commodity single-GPU workstations constrained to 20–40 GB of host RAM, conventional SSD offloading through `mmap` or pageable host caches collapses under Linux OS Page Cache thrashing, pageable-to-pinned double copies, and synchronous storage tail latency.

We present **TierMoE-EXL3**, a three-tier MoE inference and serving engine built on ExLlamaV3 that orchestrates **GDDR6X VRAM (L1)**, a **Pure-Pinned Exclusive Victim-Cache host RAM pool (L2)**, and a **4KB-aligned `O_DIRECT` NVMe binary store (L3)**. TierMoE-EXL3 introduces five tightly coupled systems techniques: (1) offline 4KB-aligned expert slab packing that allows every cold NVMe miss to execute as a single `O_DIRECT` `os.preadv()` directly into CUDA page-locked staging memory (`6.26 GB/s` 8-thread, zero OS Page Cache, zero extra CPU copy); (2) a strictly exclusive L2 victim-cache invariant ($\text{VRAM} \cap \text{L2} = \emptyset$) fed asynchronously via a dedicated `demote_stream`; (3) Windowed-LFU (W-LFU) VRAM replacement paired with **Prefill Scan-Bypass** to protect decode hot sets during long-context ingestion; (4) Multi-Token Prediction (MTP) speculative decoding as a storage I/O bandwidth multiplier; and (5) an optional, storage-aware **NVMe-only tail pruning** mode (Track B, disabled by default) that skips only extreme-tail router assignments missing both VRAM and L2.

Evaluated on **DeepSeek-V4.1-Flash-1017** (`748B` parameters, EXL3 `2.25bpw`, `148 GiB` on disk) using a single **48 GB RTX 4090** and **30 GB host RAM budget** (`35.2 GiB` measured MaxRSS), TierMoE-EXL3 achieves:
- **Speedup vs. Unmodified Vanilla ExLlamaV3:** Compared to unmodified vanilla ExLlamaV3 running on the same GPU (`4.58–6.29 tok/s` NoMTP, `5.62–7.44 tok/s` MTP3 on the smaller `1.68bpw` checkpoint), TierMoE-EXL3 delivers **`2.6×–3.4×` faster strictly lossless decode** (`3.2×–4.2×` with Track B `τ=0.15`) even on the **34% larger `2.25bpw` checkpoint**, and **`3.5×` faster 500K prefill** (`126.0` vs. `36.0 tok/s`).
- **Strictly Bit-Exact Lossless (Track A, `0.00%` skip):** `19.30 tok/s` sustained decode (`25.68 tok/s` peak with `MTP6`), **`30/30 (100.0%)`** on full 30-question MATH-500 Lv4–5 (`18.16 tok/s` sustained, `28.00 tok/s` peak with `MTP3`) and **`16/16 (100.0%)`** on 4K multi-hop CoT reasoning—using **3.37× less host RAM** (`35.2` vs `118.9 GiB` MaxRSS) while running **20% faster** than a 112 GB pageable-L2 baseline (`15.14 tok/s`, `28/30`).
- **NVMe-Only Tail Pruning (Track B, $\tau = 0.15$, `2.66%` skip):** `23.64 tok/s` sustained decode (**`30.73 tok/s`** peak), cutting NVMe read volume by **37.6%** (`853 → 532 GB`) and stage fetch wait by **45.6%** while maintaining **`30/30 (100.0%, 0 truncations)`** on MATH-500 Lv4–5.
- **Extreme Long Context:** `126.0 tok/s` lossless Prefill and `11.67 tok/s` Decode at **500,039 input tokens** (`46.0 GB` peak VRAM, `35.8 GiB` MaxRSS, `20.18 TB` DMA streamed cleanly, `9/16` multi-hop reasoning—exact parity with a `92.8 GiB` lossless baseline).

We also report rigorous negative results—including why blind cross-layer lookahead degrades decode by `-23.6%` and why VRAM over-allocation triggers a `-60.2%` allocator-fragmentation collapse—offering actionable design guidelines for low-RAM MoE inference systems.

---

## 1. Introduction

Sparse Mixture-of-Experts (MoE) architectures decouple total parameter capacity from per-token FLOPs by routing each token to only a small active subset of experts per layer. While active computation fits comfortably on a single high-end consumer GPU, *weight storage* does not: a complete `DeepSeek-V4.1-Flash-1017` EXL3 checkpoint occupies **`~313–351 GB`** (`110–148 GiB` of quantized weights across `40` layers $\times$ `384` routed experts, plus a **`202.8 GB`** `ngram_embedding.safetensors` table). Consequently, conventional deployments require **4× 48 GB GPUs (`168 GB` VRAM, TP=4) plus `300–350+ GB` host RAM** for full residency (or `256–512 GB` multi-channel server DRAM for CPU-offload frameworks).

Existing local inference engines address this memory wall through two dominant paradigms, both of which fail on single-GPU, low-RAM workstations:
1. **CPU-Offload / Full-DRAM Residency** (e.g., `llama.cpp`, `KTransformers`): Keeps all non-VRAM experts resident in host DRAM and executes cold experts on CPU cores or streams them from RAM. Achieving `15–25 tok/s` requires `256–512 GB` of multi-channel server DRAM—infeasible on standard `32–64 GB` desktops or shared single-GPU nodes.
2. **OS-Managed Disk Offloading (`mmap` / Pageable L2)**: Relies on Linux page cache or pageable host memory pools backed by NVMe. Under tight RAM limits (`20–40 GB`), the OS page cache thrashes continuously, every H2D transfer incurs a hidden pageable-to-pinned double copy in the CUDA driver, and long-context Prefill sweeps evict the entire Decode working set.

**Key Question:** *Can a single 48 GB GPU paired with only 20–40 GB of host RAM and a local NVMe SSD sustain interactive (`19–24 tok/s`), bit-exact lossless reasoning on a 748B MoE model—even up to 500K context?*

We answer affirmatively with **TierMoE-EXL3**. Our core insight is that once a `~35–36.5 GB` VRAM hot pool captures `~89–90%` of decode expert activations, **the remaining `~10%` of VRAM misses exhibit strong medium-term temporal locality** that a strictly *exclusive*, page-locked `30 GB` host RAM tier can absorb (`64.5–70.0%` miss capture), leaving only `~3–3.5%` of total expert accesses to touch NVMe—provided those rare NVMe misses bypass the OS page cache entirely via 4KB-aligned `O_DIRECT` reads straight into pinned memory.

### Contributions

1. **Direct-to-Pinned 4KB-Aligned NVMe Expert Store:** An offline slab packer and `O_DIRECT` `preadv` reader that matches GPU VRAM layout byte-for-byte, raising NVMe expert read throughput from `2.75–4.90 GB/s` (safetensors scatter) to `5.20–6.26 GB/s` (`1.83 ms/expert`) with zero OS Page Cache usage and zero CPU memcpy.
2. **Pure-Pinned Exclusive Victim-Cache L2 ($\text{VRAM} \cap \text{L2} = \emptyset$):** A zero-duplication host memory tier updated asynchronously over a dedicated `demote_stream` with a pre-allocated CUDA Event ring, reducing host MaxRSS by **3.37×** while *outperforming* a 112 GB pageable-L2 baseline by **+20%**.
3. **Phase-Aware Tier Control (W-LFU + Prefill Scan-Bypass + MTP Amortization):** Joint orchestration of decode frequency tracking, scan-resistant long-context prefill (`126.0 tok/s` at 500K tokens), and Multi-Token Prediction (`MTP6`) to amortize I/O stalls across verified tokens.
4. **Storage-Aware NVMe-Only Tail Pruning (Track B) & Quantitative Negative Results:** A strictly opt-in pruning rule (`nvme_skip_tau=0.15`) that cuts NVMe read volume by `37.6%` (`+22.5%` decode speed, `30/30` MATH-500) by skipping only `2.66%` of extreme-tail NVMe misses, alongside root-cause analyses of failed designs (blind lookahead `-23.6%`, VRAM allocator exhaustion `-60.2%`).

---

## 2. Workload Characterization & Bottleneck Analysis

### 2.1 Target Model Anatomy

We evaluate on `DeepSeek-V4.1-Flash-1017` quantized with ExLlamaV3 (`EXL3`) at `2.25bpw` (`148 GiB` total shards). Routed MoE parameters span $L = 40$ layers with $E = 384$ routed experts per layer ($15,360$ total experts):
- **Layers 0–5** (higher quantization precision): `11.10 MB` per expert.
- **Layers 6–39**: `8.89 MB` per expert.
- **Aggregate packed MoE footprint**: `145.93 GB` (`136 GiB`), averaging `9.50 MB` per expert.

Shared dense layers, attention projections, embeddings, Q4 KV cache, and the MTP speculative draft head remain permanently GPU-resident (`~10.5–11.5 GB` depending on context length), leaving `33.0–36.5 GB` of usable VRAM on a `48 GB` (`51.53 GB` physical) RTX 4090 for the dynamic expert cache—roughly `84–85` hot decode slots per layer (`22%` of total experts).

### 2.2 Routing Skew and the Case Against Inclusive Host Caches

Tracing `3,072` tokens across `1,124` decode steps per layer reveals heavy routing skew:
- **L1 (VRAM, ~85 slots/layer = 22.1% of experts)** captures **`88.5–90.1%`** of all decode expert activations (`34.3%` of layers experience zero VRAM misses in steady-state serving).
- An **inclusive** `30 GB` host RAM cache (`~85` slots/layer) wastes almost its entire capacity storing the exact same hot experts already cached in VRAM, yielding near-zero miss reduction.
- An **exclusive** `30 GB` victim cache ($\text{VRAM} \cap \text{L2} = \emptyset$, `~84` additional distinct experts/layer) extends the combined GPU+RAM footprint to `~169` distinct experts/layer (`44%` of all experts), capturing **`64.5–70.0%`** of all VRAM misses and raising the combined VRAM+L2 hit rate to **`96.2–97.8%`**.

### 2.3 Why Cross-Layer Lookahead Fails

A common heuristic in MoE offloading is to predict layer $l+1$'s experts using layer $l$'s hidden state or router logits and prefetch them from SSD. Our offline trace analysis of `DeepSeek-V4.1-Flash-1017` shows that while *overall* top-$k$ recall from layer $l \to l+1$ is `73.1–73.6%`, **cold-miss recall** (predicting the specific experts that actually miss VRAM+L2!) is only **`52.8%` (`prev_in`) to `59.0%` (`prev_out`)**. Consequently, `41–47%` of speculative NVMe fetches are wasted I/O that contend with synchronous demand reads on the same NVMe queue—directly explaining the `-23.6%` slowdown measured in Section 5.

---

## 3. TierMoE-EXL3 System Design

### 3.1 One-Shot 4KB-Aligned Direct-to-Pinned NVMe Store

In raw EXL3 safetensors checkpoints, each expert consists of multiple quantized tensors (`gate`, `up`, `down`, scales/trellis metadata) scattered across byte offsets unaligned to filesystem blocks. Reading an expert via standard `O_DIRECT` requires over-reading 4KB-aligned chunks into temporary staging buffers and scattering them via NumPy/CPU copies into a packed VRAM-compatible slab.

TierMoE-EXL3 introduces a one-time offline packer (`tiermoe/pack.py`) that serializes every `(layer, expert)` in **exact GPU VRAM-slab byte order** padded to a 4KB boundary:
$$\text{offset}(l, e) = \text{layer\_offset}[l] + e \cdot \left\lceil \frac{B_l}{4096} \right\rceil \cdot 4096$$
where $B_l$ is the packed expert byte size in layer $l$.

At runtime (`tiermoe/lowram_store.py`), we allocate a `178 MB` **double-buffered Demand Staging pool** in CUDA page-locked memory (`pin_memory=True`) whose base pointers are explicitly 4KB-aligned. Each cold NVMe miss dispatches to an 8-thread I/O pool executing a **single `os.preadv(fd, [mv], offset)`** on an `O_DIRECT` file descriptor directly into the pinned staging slot. Once the syscall returns, `copy_stream` initiates an asynchronous PCIe H2D DMA straight from the same pinned address into a GDDR6X bounce slot—achieving **zero OS Page Cache pollution and zero intermediate CPU memcpy**. Buffer reuse is synchronized via lightweight CUDA events (`torch.cuda.Event`), eliminating global device synchronization.

### 3.2 Pure-Pinned Exclusive Victim-Cache L2 ($\text{VRAM} \cap \text{L2} = \emptyset$)

The host RAM tier (`20–40 GB`) is allocated as contiguous 4KB-aligned `pin_memory=True` slabs partitioned across layers (`~113` slots/layer at `40 GB`, `~84` slots/layer at `30 GB`, `~56` slots/layer at `20 GB`), indexed by an $O(1)$ per-layer LRU table.

**Strict Exclusivity Protocol:**
1. **L2 Hit → Promote to VRAM:** Expert $e$ is DMA-copied directly from its pinned L2 slot to a VRAM bounce/hot slot via `copy_stream`, and its L2 slot is immediately freed (popped).
2. **VRAM Eviction → Async Demote to L2:** When W-LFU evicts victim expert $v$ from VRAM to make room for $e$, $v$ is copied asynchronously from VRAM into a free (or LRU-evicted) pinned L2 slot over a **dedicated `demote_stream`** synchronized via a 32-slot pre-allocated CUDA Event ring, overlapping D2H eviction with subsequent layer compute.
3. **Graceful Unpinning:** On `SIGTERM`/`SIGINT` or `engine.close()`, all pinned slabs are explicitly released before process termination, ensuring `<2s` teardown even on older Linux kernels where abrupt exit with large pinned regions triggers lengthy kernel unpin stalls.

### 3.3 W-LFU VRAM Eviction and Prefill Scan-Bypass

Each MoE layer's VRAM expert pool is split dynamically by execution phase:
- **Decode Mode** (e.g., `85` hot resident slots + `8` bounce slots per layer at `35.5 GB`): Maintains per-expert decayed access counts (Windowed-LFU). Experts fetched from L2 or NVMe are evaluated against the least-frequently-used resident slot and promoted asynchronously when hotter.
- **Prefill Mode (Scan-Bypass)** (e.g., `61` preserved hot slots + `2 × 16` double-buffered ping-pong bounce slots): During long-context Prefill (`4K–500K` tokens), token batches activate nearly all 384 experts uniformly. Promoting prefill experts into L1 or L2 would flush the decode hot working set. TierMoE-EXL3 therefore executes non-resident prefill experts in double-buffered ping-pong bounce slots (overlapping group $g+1$ fetch/DMA with group $g$ GEMM) while **bypassing L1 promotion and L2 insertion**. Short prompts (`bsz <= 96`) use fine-grained micro-batching to minimize TTFT.

### 3.4 Speculative Decoding (MTP) as an I/O Bandwidth Multiplier

In single-stream (`batch_size=1`) autoregressive decoding, reading an expert from NVMe or L2 amortizes over only `1` token. With ExLlamaV3's Multi-Token Prediction (MTP) draft head verifying $K$ draft tokens in a single target forward pass (`bsz = K + 1`), an expert loaded into VRAM serves all $K + 1$ candidate tokens simultaneously, yielding $1 + \alpha K$ accepted tokens per layer sweep (for acceptance rate $\alpha \approx 0.72\text{--}0.78$). Thus, increasing $K$ from `3` to `6` with dynamic draft length adaptation (`dynamic_draft_tokens=True`) directly multiplies effective tokens per GB of PCIe/NVMe traffic.

### 3.5 Optional Track-B Storage-Aware NVMe-Only Tail Pruning

Stage profiling (Section 4.5) reveals that `68.3%` of lossless offload latency comes from waiting on rare NVMe cold misses, many of which carry tiny router weights ($w < 0.15$). TierMoE-EXL3 supports two explicit operating modes:
- **Track A (`nvme_skip_tau = 0.0`, default):** Strictly bit-exact lossless; `0` assignments skipped.
- **Track B (`nvme_skip_tau = \tau > 0`, opt-in):** For token $i$ in layer $l$, a routed expert $e$ with normalized gate weight $w_{i,e}$ is skipped **if and only if** all four safety invariants hold:
  1. **Storage Gate:** $e \notin \text{L1}_l \cup \text{L2}_l$ (VRAM hits and L2 RAM hits are *never* skipped).
  2. **Layer Protection:** $l \ge 6$ and $l < L - 5$ (first 6 and last 5 layers are strictly lossless).
  3. **Weight Threshold:** $w_{i,e} < \tau$ (recommended $\tau = 0.15$).
  4. **Minimum Active Floor:** Token $i$ retains at least $k_{\min} = 4$ active experts.

Because only cold NVMe misses in middle layers with low router weight qualify, $\tau = 0.15$ skips just **`2.66%`** of total expert assignments yet eliminates **`37.6%`** of NVMe read bytes.

---

## 4. Experimental Evaluation

### 4.1 Experimental Setup

- **Hardware:** Single NVIDIA RTX 4090 (`48 GB` modded VRAM, `51.53 GB` usable, PCIe 4.0 x16), `20–40 GB` host pinned L2 budgets, local PCIe NVMe SSD.
- **Model:** `DeepSeek-V4.1-Flash-1017` EXL3 `2.25bpw` (`748B` total parameters, `148 GiB` shards), Q4 quantized KV cache (`k_bits=4, v_bits=4`), MTP speculative head.
- **Baselines:**
  1. **Unmodified Vanilla ExLlamaV3** (`1.68bpw`, local NVMe offload on the exact same 48 GB RTX 4090): `4.58–6.29 tok/s` (NoMTP) and `5.62–7.44 tok/s` (MTP3), plus early lossless VRAM-LRU (`6.33 tok/s` sustained on the 120Q hard benchmark: MMLU-Pro `40/60`, MATH-500 `21/30`, HumanEval `22/30`, `83/120 = 69.2%`, `PPL = 2.4326`, `100.0%` top-1 agreement).
  2. **Earlier 500K Exact Baseline** (`1.68bpw`, `92.8 GiB` RSS, no Scan-Bypass / no 4KB packing): `36.0 tok/s` Prefill (`TTFT = 13,887s`), `9/16 (56.2%)` multi-hop reasoning.
  3. **Earlier Large-RAM Hybrid-L2 Baselines** (pinned hot + large pageable cold L2) at `1.68bpw` (`86 GB` RAM / `92.6 GiB` RSS) and `2.25bpw` (`112 GB` RAM / `118.9 GiB` RSS).
- **Workloads:**
  1. **MATH-500 Lv4–5 (Full 30Q):** 12 Level-4 + 18 Level-5 competition math problems (`max_new_tokens=6144`, thinking mode).
  2. **MTP & Stage-Profiling Sweep:** 6 representative Lv5 MATH-500 problems across `MTP3–MTP7`, static vs dynamic draft, and $\tau \in \{0.0, 0.15, 0.18\}$.
  3. **Long-Context Scaling:** `4K`, `8K`, `32K`, and `500K` (`500,039` tokens) multi-hop synthetic reasoning suite (16 questions across `chain`, `amendment`, `comparison`, `exception`).
  4. **Live OpenAI Production Serving Trace:** 33 consecutive live API requests (`36,390` tokens) at `40 GB` RAM / `128K` KV cache.

### 4.2 NVMe `O_DIRECT` Packing Micro-Benchmark

| Access Method | 1-Thread BW | 8-Thread BW | Latency / Expert (9.5 MB) | Page Cache | Extra Copy |
|---|---:|---:|---:|---:|---:|
| Safetensors `O_DIRECT` + NumPy Scatter | 2.75–2.83 GB/s | 4.60–4.90 GB/s | 3.30–3.40 ms | None | Yes |
| **Packed 4KB `O_DIRECT` → Pinned `preadv`** | **4.70–5.20 GB/s** | **6.22–6.26 GB/s** | **1.83–2.02 ms** | **None** | **None** |

Direct-to-pinned 4KB packing delivers a **`1.8×` single-thread** and **`1.3×` 8-thread** throughput gain while passing `32/32` random bit-exact checks against source safetensors.

### 4.3 Host RAM Scaling (`20 GB` / `30 GB` / `40 GB`, `35.0 GB` VRAM Expert Pool, `MTP3`, 12Q MATH-500)

| Host L2 Budget | MaxRSS | Peak VRAM | 32K Prefill | Track A (`τ=0.0`) | Track B (`τ=0.15`, skip%) | L2 Miss-Capture |
|---:|---:|---:|---:|---:|---:|---:|
| 20 GB | 25.43 GiB | 47.13 GB | 162.3 tok/s | 15.54 tok/s (`12/12`) | 20.56 tok/s (`12/12`, `3.17%`) | 47.2% → 55.8% |
| **30 GB** | **35.43 GiB** | **47.11 GB** | **164.0 tok/s** | **18.41 tok/s (`12/12`)** | **22.11 tok/s (`12/12`, `2.74%`)** | **64.5% → 70.0%** |
| 40 GB | 46.21 GiB | 47.11 GB | 167.9 tok/s | 19.15 tok/s (`12/12`) | 23.62 tok/s (`12/12`, `2.18%`) | 68.6% → 75.1% |

Expanding host L2 from `20 GB → 30 GB` produces the sharpest throughput knee (`+18.5%` lossless decode; `+17.3 pp` L2 miss-capture). Moving to `40 GB` provides an additional `+4.0%` lossless (`+6.8%` Track B) gain as combined VRAM+L2 hit rate approaches `97.8%`.

### 4.4 Before vs. After & Full Problem-Solving Accuracy (`MATH-500 Lv4–5`, Multi-Hop CoT, 120Q Hard Benchmark)

| System & Mode | Quant | Host RAM (MaxRSS) | Peak VRAM | Score / Accuracy | Trunc | Sustained | Peak | Skip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unmodified Vanilla ExLlamaV3** (`NoMTP`) | 1.68bpw | `7.2 GiB` | 37.30 GB | — (speed baseline) | — | 4.58–6.29 tok/s | — | 0.00% |
| **Unmodified Vanilla ExLlamaV3** (`MTP3`) | 1.68bpw | `7.3 GiB` | 41.48 GB | — (MTP baseline) | — | 5.62–7.44 tok/s | — | 0.00% |
| Early Lossless VRAM-LRU (`120Q Hard`) | 1.68bpw | `10.4 GiB` | 45.98 GB | `83/120` (`69.2%`: MMLU 40/60, MATH 21/30, HE 22/30) | — | 6.33 tok/s | — | 0.00% |
| Hybrid-L2 Baseline (`chat`, MATH 30Q) | 1.68bpw | 86 GB (`92.5 GiB`) | 47.46 GB | `26/30` (`86.7%`, Lv4 `12/12`, Lv5 `14/18`) | 4 | 22.27 tok/s | — | 0.00% |
| Hybrid-L2 Baseline (`think`, MATH 30Q) | 1.68bpw | 86 GB (`92.6 GiB`) | 47.46 GB | `27/30` (`90.0%`, Lv4 `12/12`, Lv5 `15/18`) | 3 | 19.85 tok/s | — | 0.00% |
| Hybrid-L2 Baseline (`chat`, MATH 30Q) | 2.25bpw | 112 GB (`118.8 GiB`) | 46.41 GB | `26/30` (`86.7%`, Lv4 `11/12`, Lv5 `15/18`) | 2 | 14.82 tok/s | — | 0.00% |
| Hybrid-L2 Baseline (`think`, MATH 30Q) | 2.25bpw | 112 GB (`118.9 GiB`) | 46.42 GB | `28/30` (`93.3%`, Lv4 `12/12`, Lv5 `16/18`) | 1 | 15.14 tok/s | — | 0.00% |
| **TierMoE Track A (Lossless, MATH 30Q)** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **46.59 GB** | **`30/30` (`100.0%`, Lv4 `12/12`, Lv5 `18/18`)** | 1 | **18.16 tok/s** | **28.00** | **0.00%** |
| **TierMoE Track B (`τ=0.15`, MATH 30Q)** | **2.25bpw** | **30 GB (`35.3 GiB`)** | **46.59 GB** | **`30/30` (`100.0%`, Lv4 `12/12`, Lv5 `18/18`)** | **0** | **21.65 tok/s** | **28.70** | **2.71%** |

In addition to `30/30` on competition math, TierMoE Track A achieves **`16/16 (100.0%)`** on 4K multi-hop CoT dossier reasoning across all three RAM budgets (`20/30/40 GB`) and **`9/16 (56.2%)`** at 500K tokens—matching the `92.8 GiB` lossless baseline (`9/16`) while accelerating 500K Prefill by **`3.5×`** (`126.0` vs `36.0 tok/s`). Overall, TierMoE delivers **`2.6×–3.4×` faster lossless decode** (`3.2×–4.2×` with Track B) than unmodified vanilla ExLlamaV3 even on the 34% larger `2.25bpw` checkpoint, while cutting MaxRSS by **`3.37×`** (`35.24` vs `118.87 GiB`) and running **`+20.0%` faster** than the 112 GB pageable-L2 baseline.

### 4.5 MTP Speculative Sweep & Stage-Level Profiling (`30 GB` RAM, `36.5 GB` VRAM Expert Pool)

| Config | `τ` | Draft `K` | Dyn | Score | Sustained | Peak | Accept | VRAM Hit | Skip | NVMe GB |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| `trackA_mtp3` | 0.00 | 3 | No | 6/6 | 18.18 tok/s | 21.65 | 77.79% | 89.30% | 0.00% | 691.5 |
| `trackA_mtp4` | 0.00 | 4 | No | 6/6 | 19.07 tok/s | 25.57 | 76.19% | 89.38% | 0.00% | 717.0 |
| `trackA_mtp6` | 0.00 | 6 | No | 6/6 | 19.05 tok/s | 25.68 | 73.97% | 89.37% | 0.00% | 718.6 |
| **`trackA_mtp6_dyn`** | **0.00** | **6** | **Yes** | **6/6** | **19.30 tok/s** | **24.11** | **72.13%** | **90.11%** | **0.00%** | **853.3** |
| `trackB_tau0.15_mtp3` | 0.15 | 3 | No | 6/6 | 21.74 tok/s | 26.21 | 74.86% | 88.87% | 2.57% | 548.2 |
| **`trackB_tau0.15_mtp6_dyn`** | **0.15** | **6** | **Yes** | **6/6** | **23.64 tok/s** | **30.73** | **72.81%** | **89.22%** | **2.66%** | **532.2** |
| `trackB_tau0.18_mtp6_dyn` | 0.18 | 6 | Yes | 6/6 | 23.82 tok/s | 28.88 | 73.14% | 87.52% | 4.15% | 453.3 |

**Stage-Level Latency Breakdown:** In `trackA_mtp6_dyn`, offload overhead splits into `fetch` (`134.35s`, **68.3%**), `promote` (`38.02s`, **19.3%**), `cold_exec` (`14.66s`, **7.5%**), `dma` launch (`9.07s`, **4.6%**), and `sel_sync` (`0.61s`, **0.3%**). Enabling `τ=0.15` slashes `fetch` by **`-45.6%`** (`73.08s`) and `promote` by `-35.5%` (`24.54s`), whereas pushing further to `τ=0.18` adds only `+0.18 tok/s` (`23.64 → 23.82`) while increasing skips by `+56%` (`2.66% → 4.15%`), confirming `τ=0.15` as the Pareto knee.

### 4.6 Long-Context Scaling (`4K → 500K → 1M`), Q4-vs-FP16 Attribution & Live Serving Trace

**A. Strictly Lossless `2.25bpw` Scaling (`30 GB` RAM, Q4 KV, Prefill Scan-Bypass):**
Across `4K` (`4,135` tok), `8K` (`8,231` tok), `32K` (`32,807` tok), and `500K` (`500,039` tok), Prefill Scan-Bypass sustains `97.7–110.3 tok/s` (`4K`, `16/16` multi-hop CoT), `146.1 tok/s` (`8K`, `157.0` at 40 GB RAM), `164.0 tok/s` (`32K`, `167.9` at 40 GB RAM), and **`126.0 tok/s` at `500K`** (**`3.5×` faster** than the `36.0 tok/s`, `92.8 GiB` pre-Scan-Bypass baseline) with `11.67 tok/s` decode (`17.02 tok/s` under Track B `τ=0.15`), **`46.00 GB` peak VRAM**, **`35.82 GiB` MaxRSS**, `20.18 TB` (`2.12M` expert transfers) cleanly streamed, and **`9/16 (56.2%)`** multi-hop accuracy—matching the `92.8 GiB` lossless baseline at `2.6×` less RAM.

**B. Extreme `100K → 1,000,000` (1M) Retrieval, KV Precision Attribution & LongBench v2 (`1.68bpw` Single-GPU Study):**
- **Multi-Needle Exact Retrieval (`100K / 250K / 500K / 1,000,000` tokens):** Achieves **`3/3 (100.0%)` exact retrieval across all depths** at every single context length up to **`1,000,000` tokens** (`290.2–309.6 tok/s` prefill, `12.54–27.22 tok/s` decode, `49.43 GB` peak VRAM, `7.17 GiB` MaxRSS at 1M!).
- **Q4 KV vs. FP16 KV Controlled Attribution at 500K:** Holding policy constant (`fast + CoT`), **Q4 KV (`7/16 = 43.8%`) matches FP16 KV (`7/16 = 43.8%`) identically**, isolating Q4 KV quantization as **zero-loss** at 500K while enabling 500K–1M contexts on a single 48 GB GPU. By contrast, aggressive `~16%` cold-expert skipping drops 500K multi-hop reasoning from `9/16` (0% skip) to `7/16` (`-12.5 pp`), motivating TierMoE's strictly lossless Track A default and conservative Track B (`2.66%` skip). At `1,000,000` tokens with CoT, multi-hop reasoning remains `7/16 (43.8%)` (`49.44 GB` VRAM, `279.3 tok/s` prefill, `33.28 tok/s` decode).
- **Real-World LongBench v2 (`68.6K–174.6K` tokens, 8 multi-domain documents):** Scores **`3/8 (37.5%)`** at **`140.1 tok/s`** average prefill (`47.38 GB` VRAM, `15.28 GiB` MaxRSS).

**C. Live OpenAI API Production Trace (`40 GB` RAM, `35.5 GB` VRAM Expert Pool, `128K` Q4 KV, Track A Lossless):**
Over 33 consecutive live API requests (`36,390` generated tokens, `0%` skip), the server sustains **`16.12–17.41 tok/s`** during 13K-context × 8K-token generations (`6.53–7.28s` TTFT with KV prefix reuse) and **`18.50–26.71 tok/s`** (`34.89 tok/s` peak) on short-context hot-cache queries, maintaining `88.81%` VRAM hit rate and `~97%` combined VRAM+L2 hit rate at steady `47.60 GB` VRAM / `47.25 GiB` MaxRSS.

---

## 5. Negative Results & Engineering Lessons

1. **Blind Layer $L \to L+1$ Lookahead Prefetch (`-23.6%` Regression):** Enabling speculative next-layer NVMe prefetch on `30 GB` RAM dropped decode throughput from `10.47 → 8.00 tok/s` and reduced VRAM hit rate from `75.8% → 70.75%`. With cold-miss recall capped at `52.8–59.0%`, speculative I/O inflates NVMe read volume by `+76%` (`6,621 → 11,674` reads), starving synchronous demand reads in the NVMe submission queue. *Lesson:* On single-drive NVMe offloading, never issue speculative storage reads unless cold-miss precision exceeds `>85%`.
2. **VRAM Over-Allocation & Allocator Fragmentation (`-60.2%` Collapse):** Pushing the VRAM expert pool from `36.5 GB` to `38.0 GB` (`49.64 GB` peak on a `51.53 GB` GPU) alongside pure LRU replacement collapsed sustained decode from `19.30 → 7.68 tok/s`. Operating within `<2 GB` of physical VRAM triggers frequent PyTorch CUDA caching allocator defragmentation pauses. Reserving `3.5–4.5 GB` of allocator headroom (`35.5–36.5 GB` expert pool) eliminates stalls entirely.
3. **Large Pageable L2 vs Smaller Pure-Pinned Exclusive L2:** Our earlier `112 GB` Hybrid-L2 configuration (`118.9 GiB` RSS) ran at `15.14 tok/s`, whereas `30 GB` Pure-Pinned Exclusive L2 (`35.2 GiB` RSS) reached `18.16–19.30 tok/s`. *Lesson:* On PCIe-bound MoE offloading, **zero-copy DMA predictability beats raw pageable cache size**.

---

## 6. Related Work

- **Quantized Local MoE Engines:** `ExLlamaV3` provides high-throughput EXL3 trellis quantization kernels and MTP speculative decoding, on which TierMoE-EXL3 builds its three-tier expert scheduler. `llama.cpp` and `KTransformers` achieve strong throughput on 671B+ MoE models via CPU AMX/AVX-512 execution over 256–512 GB host DRAM, whereas TierMoE-EXL3 targets GPU-only execution under `20–40 GB` host RAM backed by `O_DIRECT` NVMe.
- **MoE Caching & Offloading Systems:** `Mixtral-Offloading`, `Pre-gated MoE`, `MoE-Infinity`, and `DeepSpeed-MoE` explore LRU/LFU expert caching and cross-layer prefetching primarily between GPU VRAM and abundant host DRAM. TierMoE-EXL3 extends this literature to the **three-tier VRAM–RAM–NVMe regime** at `748B` scale, demonstrating exclusive victim caching, `O_DIRECT` direct-to-pinned packing, Prefill Scan-Bypass, and the empirical failure mode of blind NVMe lookahead.

---

## 7. Limitations & Future Work

- **24 GB Consumer GPUs:** Our `19–24 tok/s` headline results rely on a `48 GB` GPU (`~85` hot experts/layer in VRAM). On a `24 GB` GPU (`~28–31` hot experts/layer), VRAM hit rate drops significantly and more traffic shifts to L2/NVMe; integrating adaptive per-layer capacity allocation (allocating more VRAM slots to high-skew layers) is promising future work.
- **Multi-Concurrency Serving (`batch_size > 1`):** TierMoE-EXL3 currently serializes requests with multi-turn KV prefix reuse (`batch_size=1`). Supporting multi-tenant continuous batching requires cross-request expert coalescing and chunked prefill scheduling.
- **Next-Generation I/O Paths:** Replacing POSIX `preadv` worker threads with Linux `io_uring` or NVIDIA GPUDirect Storage (GDS) could further cut the remaining `68%` `fetch` stage latency on PCIe 5.0 NVMe drives.

---

## 8. Conclusion

TierMoE-EXL3 demonstrates that interactive, bit-exact lossless inference on a **748B-parameter MoE model** does not require multi-GPU clusters or hundreds of gigabytes of server DRAM. By combining 4KB-aligned `O_DIRECT` direct-to-pinned NVMe storage, a strictly exclusive Pure-Pinned L2 victim cache, W-LFU + Prefill Scan-Bypass, and MTP6 speculative amortization, a single 48 GB RTX 4090 with `30 GB` host RAM sustains **`19.30 tok/s` losslessly** (`23.64 tok/s` with `2.66%` NVMe-only tail skip), achieves **`30/30` on MATH-500 Lv4–5**, and scales cleanly to **500K context length**.

---

## References

1. N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, and J. Dean. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*. ICLR, 2017.
2. W. Fedus, B. Zoph, and N. Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR, 23(120):1–39, 2022.
3. DeepSeek-AI. *DeepSeek-V3 Technical Report*. arXiv:2412.19437, 2024.
4. turboderp et al. *ExLlamaV3: Fast Inference Library for Quantized LLMs*. https://github.com/turboderp-org/exllamav3, 2025–2026.
5. G. Gerganov et al. *llama.cpp: LLM Inference in C/C++*. https://github.com/ggml-org/llama.cpp, 2023–2026.
6. H. Chen, W. Zhang, et al. *KTransformers: A Flexible Framework for Experiencing Cutting-Edge LLM Inference Optimizations*. https://github.com/kvcache-ai/ktransformers, 2024–2026.
7. Y. Sheng, L. Zheng, B. Yuan, Z. Li, M. Ryabinin, B. Chen, P. Liang, C. Ré, I. Stoica, and C. Zhang. *FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU*. ICML, 2023.
8. A. Eliseev and D. Mazur. *Fast Inference of Mixture-of-Experts Language Models with Offloading*. arXiv:2312.17238, 2023.
9. R. Hwang, J. Wei, S. Cao, C. Hwang, X. Tang, T. Cao, and M. Yang. *Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference*. ISCA, 2024.
10. L. Xue, Y. Fu, Z. Lu, L. Mai, and M. Marina. *MoE-Infinity: Offloading-Efficient MoE Model Serving*. arXiv:2401.14361, 2024.
11. Y. Leviathan, M. Kalman, and Y. Matias. *Fast Inference from Transformers via Speculative Decoding*. ICML, 2023.
12. F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz, and G. Synnaeve. *Better & Faster Large Language Models via Multi-Token Prediction*. ICML, 2024.
13. D. Hendrycks, C. Burns, S. Kadavath, A. Arora, S. Basart, E. Tang, D. Song, and J. Steinhardt. *Measuring Mathematical Problem Solving with the MATH Dataset*. NeurIPS Datasets and Benchmarks, 2021.
14. Y. Bai, S. Tu, J. Zhang, H. Peng, X. Wang, X. Lv, S. Zheng, J. Xu, L. Hou, Y. Dong, J. Tang, and J. Li. *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-Context Multitasks*. arXiv:2412.15204, 2024.
