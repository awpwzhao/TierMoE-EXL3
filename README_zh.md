# TierMoE-EXL3

**单张 48 GB 显卡 + 30 GB 主机内存，通过三级存储调度以 19.3–23.6 tok/s 运行 748B MoE 大模型（148 GiB EXL3 `2.25bpw`）**

**[English](README.md)** | **简体中文**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Backend](https://img.shields.io/badge/Quantization-ExLlamaV3_(EXL3)-green.svg)](https://github.com/turboderp-org/exllamav3)

**TierMoE-EXL3** 是一个基于 [ExLlamaV3](https://github.com/turboderp-org/exllamav3) 开发的单卡超大规模混合专家模型（MoE）推理与服务引擎。传统方案在本地部署 600B–750B 级 MoE 模型时，通常需要 256–512 GB 双路服务器大内存或多卡集群；TierMoE-EXL3 通过协同调度 **GDDR6X 显存（L1）**、**纯锁页排他式 Victim-Cache 内存池（L2）** 与 **4KB 对齐 `O_DIRECT` NVMe 二进制专家库（L3）**，在 **1× 48 GB RTX 4090 + 20–40 GB 主机内存 + 本地 NVMe SSD** 上流畅运行 **748B 参数量的 `DeepSeek-V4.1-Flash-1017`（EXL3 `2.25bpw`，磁盘占用 `148 GiB`）**，并实测支持高达 **500K 长上下文**。

> **硬件与评测前提透明声明**：本文所有实测数据均基于单张 **48 GB 魔改 RTX 4090**（可用显存 `51.53 GB`，PCIe 4.0 x16）、**20–40 GB** 锁页主机内存预算（实测 MaxRSS `25.4–46.3 GiB`）、本地 PCIe NVMe SSD、单并发（`batch_size=1`）本地推理以及 ExLlamaV3 量化。关于 24 GB 公版卡及多并发扩展的讨论见 [局限性与后续计划](#局限性与后续计划)。

---

## 一、改前 vs 改后：常规 4 卡 + 300G+ 内存部署 & 原版单卡 ExLlamaV3 vs TierMoE-EXL3 全面对比

一份完整的 `DeepSeek-V4.1-Flash-1017` EXL3 权重包总占用高达 **`~313–351 GB`**（`110–148 GiB` 量化 MoE 权重 + **`202.8 GB`** `ngram_embedding.safetensors`）。因此，行业常规全驻留部署需要 **4× 48 GB 显卡（TP=4，分配 `168 GB` 显存：`gpu_split: [42,42,42,42]`）+ `300–350+ GB` 主机内存**（或 CPU 卸载方案下的 `300–512 GB` 双路服务器大内存）。即便关闭内存 n-gram（`ngram_ram=False`），原版 ExLlamaV3 强行塞进单张 48 GB 4090 跑 NVMe 卸载时，速度也会暴跌至 `4.6–7.4 tok/s`。

| 部署方案 / 引擎版本 | 显卡数量（显存占用） | 量化精度 | 主机内存 (MaxRSS) | 稳态 Decode | 峰值 Decode | 500K Prefill | 核心对比 |
|---|---:|---:|---:|---:|---:|---:|---|
| **常规全驻留部署**（TP=4 + 内存 n-gram） | **4× 48 GB**（`168 GB`） | 1.68–2.25bpw | **300–350+ GB** | *(全显存 TP4)* | — | — | **4 张卡、约 10× 内存** |
| **常规 4 卡全显存部署**（`ngram_ram=False`, TP=4） | **4× 48 GB**（`168 GB`） | 1.68bpw | ~32–64 GB | *(全显存 TP4)* | — | — | **需 4 张 48G 卡（`168 GB` 显存）** |
| **原版未改动单卡 ExLlamaV3**（无 MTP，本地 NVMe） | 1× 48 GB（`37.3 GB`） | 1.68bpw | `7.2 GiB` | 4.58–6.29 tok/s | — | — | 1.0× 单卡原版基线 |
| **原版未改动单卡 ExLlamaV3**（开启 MTP3，本地 NVMe） | 1× 48 GB（`41.5 GB`） | 1.68bpw | `7.3 GiB` | 5.62–7.44 tok/s | — | — | 1.0× 单卡原版 MTP 基线 |
| 早期无损 VRAM-LRU 基线（MTP3，120 题评测） | 1× 48 GB（`46.0 GB`） | 1.68bpw | `10.4 GiB` | 6.33 tok/s | — | — | 1.0× |
| 早期 500K 无损基线（无 Scan-Bypass / 无 4K 打包） | 1× 48 GB（`47.9 GB`） | 1.68bpw | `92.8 GiB` | 12.44–13.83 tok/s | — | 36.0 tok/s | 1.0×（500K Prefill 基线） |
| 早期大内存 Hybrid-L2 基线（可分页+锁页混合） | 1× 48 GB（`46.4 GB`） | 2.25bpw | 112 GB (`118.9 GiB`) | 15.14 tok/s | — | — | 2.0–2.7× |
| **TierMoE Track A — 绝对无损（`MTP3`）** | **1× 48 GB（`46.6 GB`）** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **18.16 tok/s** | **28.00 tok/s** | **126.0 tok/s** | **卡数减 75% · 单卡快 2.4–3.2× · 500K 快 3.5×** |
| **TierMoE Track A — 绝对无损（`MTP6 dyn`）** | **1× 48 GB（`48.1 GB`）** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **19.30 tok/s** | **25.68 tok/s** | **126.0 tok/s** | **卡数减 75% · 单卡快 2.6–3.4× · 500K 快 3.5×** |
| **TierMoE Track B — NVMe 尾部轻剪（`τ=0.15`, `MTP6 dyn`）** | **1× 48 GB（`48.1 GB`）** | **2.25bpw** | **30 GB (`35.2 GiB`)** | **23.64 tok/s** | **30.73 tok/s** | **126.0 tok/s** | **卡数减 75% · 单卡快 3.2–4.2× · 500K 快 3.5×** |

> 相比常规 **4× 48 GB 显卡（`168 GB` 显存）+ `300–350 GB` 内存** 部署，TierMoE-EXL3 将**显卡数量直砍 75%（`4 卡 → 1 卡`）**、**主机内存压缩近 10 倍（`350 GB → 35.2 GiB` MaxRSS，配合按需磁盘 n-gram）**，同时还从 `1.68bpw` 升级至更高精度的 **`2.25bpw`（`148 GiB`）**；在同单卡上比未改动原版 ExLlamaV3 **绝对无损快 `2.6×–3.4×`**（Track B 快 **`3.2×–4.2×`**），500K Prefill 快 **`3.5×`**，比 112 GB 大内存可分页基线 **省 `3.37×` 内存且快 `+20%`**。

---

## 二、做题正确率与复杂推理评测汇总

### 2.1 竞赛数学 —— 完整 30 题 `MATH-500 Lv4–5`（12 题 Lv4 + 18 题 Lv5）

| 系统与推理模式 | 量化精度 | 主机 MaxRSS | 总正确率 | Lv4 正确 | Lv5 正确 | 截断题数 | 稳态速度 | NVMe 跳过率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid-L2 大内存基线（`chat`，上限 4096） | 1.68bpw | `92.5 GiB` | 26/30 (86.7%) | 12/12 | 14/18 | 4 | 22.27 tok/s | 0.00% |
| Hybrid-L2 大内存基线（`think`，上限 6144） | 1.68bpw | `92.6 GiB` | 27/30 (90.0%) | 12/12 | 15/18 | 3 | 19.85 tok/s | 0.00% |
| Hybrid-L2 大内存基线（`chat`，上限 4096） | 2.25bpw | `118.8 GiB` | 26/30 (86.7%) | 11/12 | 15/18 | 2 | 14.82 tok/s | 0.00% |
| Hybrid-L2 大内存基线（`think`，上限 6144） | 2.25bpw | `118.9 GiB` | 28/30 (93.3%) | 12/12 | 16/18 | 1 | 15.14 tok/s | 0.00% |
| **TierMoE Track A — 绝对无损（`think`, 30G RAM）** | **2.25bpw** | **`35.2 GiB`** | **30/30 (100.0%)**\* | **12/12** | **18/18** | 1\* | **18.16 tok/s**（峰值 `28.0`） | **0.00%** |
| **TierMoE Track B — `τ=0.15`（`think`, 30G RAM）** | **2.25bpw** | **`35.3 GiB`** | **30/30 (100.0%)** | **12/12** | **18/18** | **0** | **21.65 tok/s**（峰值 `28.7`） | **2.71%** |

*\*说明：Track A 中有 1 道题在输出正确 `\boxed{}` 答案后继续延展解释达到 6144 token 上限。此外，在 20 GB / 30 GB / 40 GB 三档内存扩展测试（12 题 Lv4–5）中，Track A（`τ=0.0`）与 Track B（`τ=0.15`）在全部三档内存下均取得 **12/12 (100.0%)**；在 6 题 Lv5 MTP3–MTP7 扫描中全部 10 组配置均取得 **6/6 (100.0%)**。*

### 2.2 长上下文扩展与归因实测（单卡 48G 4090：`4K → 500K → 1M` Tokens）

**A. 绝对无损 `2.25bpw` 长上下文实测（30 GB 内存，Q4 KV，Prefill Scan-Bypass）：**

| 上下文长度 | Prefill 速度 | Decode 速度 | 峰值显存 | 主机 MaxRSS | 多跳 CoT 推理 (16 题) | 说明 |
|---:|---:|---:|---:|---:|---:|---|
| **`4K`** (`4,135` tok) | 97.7–110.3 tok/s | 13.24–15.27 tok/s | 46.93 GB | 35.20 GiB | **16/16 (100.0%)** (`v5.2`) | 链式/修订/比较/例外全满分 |
| **`8K`** (`8,231` tok) | **146.1 tok/s**（40G 达 `157.0`） | **15.91 tok/s**（40G 达 `20.28`） | 47.08 GB | 35.29 GiB | — | Scan-Bypass 零污染 |
| **`32K`** (`32,807` tok) | **164.0 tok/s**（40G 达 `167.9`） | **16.87 tok/s** | 47.11 GB | 35.42 GiB | — | Scan-Bypass 零污染 |
| **`500K`** (`500,039` tok, Track A 无损) | **126.0 tok/s**（较旧基线 `36.0` **快 3.5×**） | **11.67 tok/s** | **46.00 GB** | **35.82 GiB** | **9/16 (56.2%)** | 与 `92.8 GiB` 大内存无损基线**完全持平**；流式搬运 `20.18 TB` |
| **`500K`** (`500,039` tok, Track B `τ=0.15`) | 126.0 tok/s（复用 KV） | **17.02 tok/s** | 46.00 GB | 35.82 GiB | 8/16 (50.0%) | 500K 下 Decode 再提速 `+45.8%` |

**B. 极限 `100K → 1,000,000` (1M) 上下文大海捞针、Q4 vs FP16 归因与 LongBench v2（`1.68bpw`，单卡 48G 4090）：**

| 评测任务 / 归因实验 | 上下文长度 | 正确率 / 得分 | Prefill | Decode | 峰值显存 | MaxRSS | 核心结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| **多深度精确捞针（3 针全位置）** | **`100K`** | **3/3 (100.0%)** | 308.3 tok/s | 18.96 tok/s | 46.65 GB | 4.71 GiB | 前/中/后全深度 100% 精确命中 |
| **多深度精确捞针（3 针全位置）** | **`250K`** | **3/3 (100.0%)** | 309.6 tok/s | 12.54 tok/s | 47.09 GB | 5.13 GiB | 全深度 100% 精确命中 |
| **多深度精确捞针（3 针全位置）** | **`500K`** | **3/3 (100.0%)** | 299.6 tok/s | 27.22 tok/s | 47.87 GB | 6.21 GiB | 全深度 100% 精确命中 |
| **多深度精确捞针（3 针全位置）** | **`1,000,000` (1M)** | **3/3 (100.0%)** | **290.2 tok/s** | **24.30 tok/s** | **49.43 GB** | **7.17 GiB** | **单张 48G 4090 跑通 100 万上下文精确检索** |
| **500K 多跳推理 KV 精度归因** | `500K` | **7/16 (Q4) = 7/16 (FP16)** | 280.4 / 258.9 | 41.6 / 38.7 | 48.0 / 43.8 GB | 82.9 / 48.5 GiB | **证明 Q4 KV 在 500K 下相对 FP16 零精度损失** |
| **1M 多跳 CoT 推理（Q4 KV）** | **`1,000,000` (1M)** | **7/16 (43.8%)** | 279.3 tok/s | 33.28 tok/s | 49.44 GB | 45.97 GiB | 百万级上下文多跳推理保持可用 |
| **LongBench v2（8 篇真实长文档）** | `68.6K–174.6K` | **3/8 (37.5%)** | 均速 140.1 tok/s | — | 47.38 GB | 15.28 GiB | 真实学术/金融/多文档长文问答 |
| **120 题综合硬核基准**（MMLU-Pro+MATH+HE） | 短上下文 | **83/120 (69.2%)** | — | 6.33 tok/s | 45.98 GB | 10.44 GiB | MMLU 40/60, MATH 21/30, HE 22/30 (PPL `2.4326`) |

完整消融实验表与分阶段延迟 Profiling 详见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 与英文技术报告 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)。

---

## 三、三级存储系统架构

```mermaid
flowchart LR
    NVMe["L3: 本地 NVMe SSD\nexperts_packed_4k.bin\n(145.9 GB, 4KB 块对齐)"]
    Stg["双缓冲 Demand Staging\n(178 MB 4KB 对齐锁页内存)\nCUDA Event 异步乒乓同步"]
    L2["L2: Pure-Pinned 排他式 Victim Cache\n(20–40 GB CUDA pin_memory)\n严格不变量: VRAM ∩ L2 = ∅\n每层 O(1) LRU"]
    Bounce["GDDR6X 双缓冲 Bounce 槽\n(Decode / Prefill 动态分区)"]
    L1["L1: GDDR6X 显存热点专家池\n(35.5–36.5 GB, W-LFU 淘汰)\nDecode 命中率 ~89–90%"]
    Compute["ExLlamaV3 EXL3 算子\n+ MTP6 投机解码验证\n+ Q4 量化 KV Cache"]

    NVMe -->|"单次 O_DIRECT preadv()\n6.22–6.26 GB/s (零 Page Cache / 零 memcpy)"| Stg
    Stg -->|"异步 PCIe H2D (copy_stream)"| Bounce
    L2 -->|"零拷贝异步 PCIe H2D"| Bounce
    Bounce --> Compute
    L1 -->|"显存原地高速计算"| Compute
    L1 -->|"异步换出 D2H\n(专用 demote_stream)"| L2
    Bounce -.->|"W-LFU 晋升\n(仅 Decode；Prefill 扫描旁路)"| L1
```

### 六大核心工程创新

1. **4KB 对齐“直读锁页内存” NVMe 专家库（`tiermoe/pack.py`, `tiermoe/lowram_store.py`）**：
   - 离线将全部 `40 × 384 = 15,360` 个 EXL3 专家按 GPU 显存 Slab 精确字节序重排并 4KB 对齐（`experts_packed_4k.bin`）。
   - 推理时每次 NVMe 冷未命中仅触发 **1 次 `O_DIRECT` `os.preadv()` 直接写入 4KB 对齐的 CUDA 锁页内存**，彻底消除 Linux OS Page Cache 抖动与中间 CPU 拷贝；单线程 / 8 线程 NVMe 读带宽由 `2.75 / 4.6 GB/s` 提升至 **`5.20 / 6.26 GB/s`**（`1.83 ms/专家`），32/32 随机位精确校验通过。
2. **Pure-Pinned 排他式 Victim-Cache L2（`VRAM ∩ L2 = ∅`）**：
   - 传统包含式缓存会白白浪费 `~35 GB` 内存去重复缓存显存里已有的热点专家；本引擎严格维护排他性：专家**仅在从显存异步换出（专用 `demote_stream` + 32 槽预分配 Event Ring）时进入 L2**，命中晋升回显存时立即从 L2 弹出。
   - 仅 `30 GB` 内存即可截获 **64.5–70.0%** 的显存未命中请求（显存 + 内存综合命中率 **`96.2–97.8%`**）。
3. **W-LFU 显存淘汰 + Prefill Scan-Bypass 扫描旁路（`tiermoe/engine.py`）**：
   - Decode 阶段采用窗口衰减频次（W-LFU）兼顾高频热点保护与话题切换适应性；
   - 长上下文 Prefill（`4K–500K`）几乎会均匀扫过全部 384 个专家，**Prefill Scan-Bypass** 让非驻留专家仅流经双缓冲 GDDR6X Ping-Pong 临时槽计算而不污染 L1/L2，实现 **32K `167.9 tok/s`**、**500K `126.0 tok/s`** 无损 Prefill。
4. **MTP 投机解码作为存储 I/O 带宽倍增器**：
   - 利用多 Token 预测（`num_draft_tokens=6`, `dynamic_draft_tokens=True`）单次前向验证多个草稿 token，将 PCIe DMA 和 NVMe 冷读延迟平摊到多个被接受的 token 上。
5. **可选 Track B：存储感知 NVMe-Only 尾部轻量剪枝（`τ = 0.15`，默认关闭）**：
   - 默认 `nvme_skip_tau = 0.0`（100% 绝对无损）。开启 `τ = 0.15` 时，**仅当**某路由分配同时满足四个安全条件才跳过：① 显存和 L2 均未命中（必然触发 NVMe 慢读）；② 位于中间层（首 6 层与尾 5 层绝对保护）；③ 路由权重 `< 0.15`；④ 当前 token 保留至少 `4` 个激活专家。
   - 仅跳过 **`2.66%`** 的总路由分配，却削减 **`37.6%`** NVMe 读流量（`fetch` 等待耗时直降 **`-45.6%`**），Decode 提速 **`+22.5%`**（`19.30 → 23.64 tok/s`，峰值 **`30.73 tok/s`**），MATH-500 仍保持 **`30/30 (100%, 0 截断)`**。
6. **生产级 OpenAI 兼容 API 服务（`tiermoe/server.py`）**：
   - 支持流式 SSE / 非流式 `/v1/chat/completions` 与 `/v1/completions`、原生 `<think>...</think>` 拆分输出 `reasoning_content` + `content`、多轮 KV 前缀复用、实时 `/health` 缓存遥测以及 `SIGTERM/SIGINT` 优雅卸载锁页内存。

---

## 四、关键负向实验复盘（哪些优化反而变慢了？）

| 实验 | 实测结果 | 根因定位 |
|---|---|---|
| **盲目跨层 `L → L+1` Lookahead 预取** | Decode **`-23.6%`**（`10.47 → 8.00 tok/s`），显存命中 `-5.1%` | 跨层**冷未命中召回率仅 `52.8–59.0%`**，近半数预取为无效 NVMe 读取，打爆队列深度并阻塞同步需求读。 |
| **显存超配（`38.0 GB` 专家池 → 峰值 `49.64 GB`）+ 纯 LRU** | Decode **`-60.2%`**（`19.30 → 7.68 tok/s`） | 逼近 `51.53 GB` 物理显存上限触发 PyTorch CUDA Allocator 频繁碎片整理卡顿；保留 `3.5–4.5 GB` 缓冲余量后卡顿彻底消失。 |
| **大内存可分页 L2（`112 GB` RAM / `118.9 GiB` RSS）** | 比 `30 GB` 纯锁页 L2 **慢 `16.6%–21.5%`** | OS Page Cache 争用与可分页→锁页双拷贝拖垮 PCIe DMA 有效带宽，证明“零拷贝确定性 > 盲目堆可分页容量”。 |

---

## 五、快速上手

### 1. 安装依赖

```bash
git clone https://github.com/turboderp-org/exllamav3
pip install -e exllamav3

git clone https://github.com/awpwzhao/TierMoE-EXL3.git
cd TierMoE-EXL3
pip install -e .
```

### 2. 一次性 4KB 对齐打包与位精确校验

```bash
tiermoe-pack \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw \
  --workers 8 \
  --verify-samples 32
```

### 3. 启动 OpenAI 兼容 API 服务

**绝对无损模式（Track A，`0%` 跳过，默认推荐）：**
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

**高速近无损模式（Track B，`τ=0.15`，仅跳过 `~2.7%` NVMe 尾部专家）：**
```bash
tiermoe-serve \
  --model-dir /path/to/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw \
  --vram-expert-gb 35.5 --ram-gb 30.0 \
  --max-context 131072 --num-draft-tokens 6 \
  --nvme-skip-tau 0.15
```

### 4. Python OpenAI SDK 调用示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:5000/v1", api_key="sk-local")

resp = client.chat.completions.create(
    model="deepseek-v4.1-flash-2.25bpw",
    messages=[{"role": "user", "content": "求解方程 3x + 7 = 28，给出简短步骤。"}],
    temperature=0.6,
    max_tokens=2048,
    extra_body={"enable_thinking": True},
)
print("【思考过程】", resp.choices[0].message.reasoning_content)
print("【最终回答】", resp.choices[0].message.content)
```

---

## 局限性与后续计划

- **24 GB 公版消费级显卡**：`19–24 tok/s` 指标依赖 `~35.5–36.5 GB` 显存专家池（48 GB 显卡）。在 24 GB 公版 4090 上可通过 `--vram-expert-gb 11.0 --ram-gb 40.0` 无损运行，但由于单层显存槽位降至约 28–31 个，更多请求将回落至 L2/NVMe，吞吐会相应下降。
- **单并发本地服务（`batch_size=1`）**：当前面向个人工作站/单租户场景（支持多轮 KV 前缀复用）；面向多并发在线服务的跨请求专家聚合与 Chunked Prefill 调度留作后续工作。
- **Linux `O_DIRECT`**：零拷贝直读依赖 Linux `O_DIRECT` + `os.preadv()`，在不支持 `O_DIRECT` 的文件系统或系统上会自动回退至标准 `pread`。

---

## 技术报告与引用

- 英文技术报告（PDF 成品）：[docs/paper/main.pdf](docs/paper/main.pdf)
- 英文技术报告（Markdown）：[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- 完整评测与消融数据：[docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- LaTeX 论文源码（可直接编译 PDF 提交 Zenodo DOI / arXiv）：[docs/paper/main.tex](docs/paper/main.tex)

```bibtex
@misc{zhao2026tiermoe,
  title  = {TierMoE-EXL3: Single-GPU 748B MoE Inference under 30 GB Host RAM via Direct-to-Pinned NVMe Storage and Exclusive Victim Caching},
  author = {Zhao, Pengwei and Zhang, Yefan and Sun, Shengzhenzhi and Zhao, Weipeng and Chen, Bin and Chen, Zhuo and Li, Yang and Peng, Wenchao and Zhang, Qicheng and Fan, Xiaobin},
  year   = {2026},
  note   = {Technical Report and Open-Source Release, Tianjin University, https://github.com/awpwzhao/TierMoE-EXL3}
}
```

## 开源协议

本项目基于 [Apache License 2.0](LICENSE) 开源，底层量化与算子基于 [ExLlamaV3](https://github.com/turboderp-org/exllamav3)。
