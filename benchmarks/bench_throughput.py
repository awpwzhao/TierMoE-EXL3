"""
Reproducible Single-GPU Throughput & Ablation Benchmark for TierMoE-EXL3.

Measures:
  1. Prefill throughput across configurable prompt lengths (with Scan-Bypass active)
  2. Sustained & peak decode throughput across MTP draft lengths and optional NVMe-only tau thresholds
  3. VRAM hit rate, L2 RAM hit capture, NVMe O_DIRECT GB/s, peak VRAM, and Host MaxRSS
  4. Optional stage-level profiling breakdown (sel_sync / fetch / dma / cold_exec / promote)

Example:
    python benchmarks/bench_throughput.py \
        --model-dir /path/to/DeepSeek-V4.1-Flash-1017-exl3-2.25bpw \
        --vram-expert-gb 35.5 --ram-gb 30.0 --taus 0.0,0.15 --drafts 3,6 --profile-stages
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import torch
from exllamav3 import ArgmaxSampler, Cache, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache import CacheLayer_quant

from tiermoe import TierMoEConfig, TierMoEEngine


DEFAULT_PROMPTS = [
    (
        "Solve step-by-step: Find all positive integer pairs (x, y) satisfying x^2 - y^2 = 2025. "
        "Explain the factorization clearly and state the exact count of valid pairs."
    ),
    (
        "Explain the systems engineering trade-offs between OS Page Cache (mmap), pageable host RAM "
        "caches, and O_DIRECT reads into CUDA page-locked memory for Mixture-of-Experts offloading on "
        "a single PCIe 4.0 GPU. Cover memory bandwidth, double-copy overhead, and tail latency."
    ),
    (
        "Write a clean, thread-safe O(1) LRU cache in Python using a doubly linked list and hash map "
        "(without collections.OrderedDict), including eviction hooks and a concise unit test suite."
    ),
]


@torch.inference_mode()
def run_generation(
    generator: Generator,
    tokenizer: Tokenizer,
    stop_ids: list[int],
    prompt: str,
    max_new_tokens: int,
) -> dict:
    input_ids = tokenizer.encode(prompt, add_bos=True, encode_special_tokens=True)
    prompt_tokens = int(input_ids.shape[-1])
    job = Job(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        stop_conditions=stop_ids,
        sampler=ArgmaxSampler(),
    )
    generator.enqueue(job)

    t0 = time.perf_counter()
    t_first = None
    first_n = 0
    gen_tokens = 0
    while generator.num_remaining_jobs() > 0:
        for res in generator.iterate():
            if res.get("stage") == "streaming":
                n_new = int(res.get("token_ids").shape[-1]) if res.get("token_ids") is not None else 1
                gen_tokens += n_new
                if t_first is None:
                    t_first = time.perf_counter()
                    first_n = n_new
    t1 = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t1 - t0)
    dec_time = max(t1 - (t_first or t0), 1e-6)
    dec_tokens = max(gen_tokens - first_n, 0)
    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "ttft_sec": round(ttft, 3),
        "prefill_tps": round(prompt_tokens / max(ttft, 1e-6), 1),
        "decode_tps": round(dec_tokens / dec_time, 2) if dec_tokens > 0 else 0.0,
        "wall_sec": round(t1 - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="TierMoE-EXL3 reproducible throughput & ablation benchmark.")
    parser.add_argument("--model-dir", required=True, help="Path to EXL3 MoE model directory.")
    parser.add_argument("--vram-expert-gb", type=float, default=35.5)
    parser.add_argument("--ram-gb", type=float, default=30.0)
    parser.add_argument("--max-context", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--taus", default="0.0,0.15", help="Comma-separated NVMe-only tau thresholds.")
    parser.add_argument("--drafts", default="3,6", help="Comma-separated MTP draft token counts.")
    parser.add_argument("--dynamic-draft", action="store_true", default=True)
    parser.add_argument("--hot-profile", default="", help="Optional path to expert hot-profile JSON.")
    parser.add_argument("--profile-stages", action="store_true", default=False)
    parser.add_argument("--out", default="", help="Optional path to save JSON benchmark results.")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    drafts = [int(x) for x in args.drafts.split(",") if x.strip()]

    eng_cfg = TierMoEConfig(
        vram_expert_budget_gb=args.vram_expert_gb,
        ram_cache_gb=args.ram_gb,
        pingpong_batch_slots=16,
        num_io_workers=8,
        hot_profile_path=args.hot_profile or None,
        enable_lookahead=False,
        nvme_skip_tau=0.0,
        nvme_min_keep=4,
        protect_first_layers=6,
        protect_last_layers=5,
        renorm_pruned=False,
        tinylfu_ratio=0.0,
        profile_stages=args.profile_stages,
    )
    engine = TierMoEEngine(model_dir, eng_cfg)
    engine.install()

    try:
        t_load = time.perf_counter()
        cfg = Config.from_directory(str(model_dir))
        cfg.infer_params.ngram_ram = False
        model = Model.from_config(cfg)
        draft = Model.from_config(cfg, component="mtp")
        tokenizer = Tokenizer.from_config(cfg)

        cache_size = ((args.max_context + 255) // 256) * 256

        def _load_cache(m):
            c = Cache(
                m,
                max_num_tokens=cache_size,
                max_batch_size=1,
                max_history=4,
                layer_type=CacheLayer_quant,
                k_bits=4,
                v_bits=4,
            )
            m.load(device=torch.device("cuda:0"), progressbar=False)
            return c

        cache = _load_cache(model)
        dcache = _load_cache(draft)
        load_sec = round(time.perf_counter() - t_load, 2)
        stop_ids = list(
            set([tokenizer.eos_token_id] + list(getattr(cfg, "eos_token_id_list", []) or [])) - {None}
        )

        # Brief warmup pass to populate VRAM + Pure-Pinned L2 working set
        warm_gen = Generator(
            model=model,
            tokenizer=tokenizer,
            cache=cache,
            draft_model=draft,
            draft_cache=dcache,
            num_draft_tokens=drafts[0],
            dynamic_draft_tokens=args.dynamic_draft,
        )
        run_generation(warm_gen, tokenizer, stop_ids, DEFAULT_PROMPTS[0], max_new_tokens=128)

        results = {
            "config": {
                "vram_expert_gb": args.vram_expert_gb,
                "ram_gb": args.ram_gb,
                "max_context": cache_size,
                "max_new_tokens": args.max_new_tokens,
                "load_sec": load_sec,
            },
            "sweeps": [],
        }

        for tau in taus:
            engine.set_runtime_policy(nvme_skip_tau=tau, enable_lookahead=False)
            for d_tok in drafts:
                engine.reset_stats()
                gen = Generator(
                    model=model,
                    tokenizer=tokenizer,
                    cache=cache,
                    draft_model=draft,
                    draft_cache=dcache,
                    num_draft_tokens=d_tok,
                    dynamic_draft_tokens=args.dynamic_draft,
                )
                runs = []
                tot_gen = 0
                tot_dec_time = 0.0
                peak_tps = 0.0
                for p in DEFAULT_PROMPTS:
                    r = run_generation(gen, tokenizer, stop_ids, p, max_new_tokens=args.max_new_tokens)
                    runs.append(r)
                    tot_gen += r["generated_tokens"]
                    if r["decode_tps"] > 0:
                        tot_dec_time += max(r["wall_sec"] - r["ttft_sec"], 1e-6)
                        peak_tps = max(peak_tps, r["decode_tps"])
                sustained_tps = round(tot_gen / max(tot_dec_time, 1e-6), 2)
                tel = engine.telemetry()
                peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                maxrss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0, 2)
                row = {
                    "tau": tau,
                    "num_draft_tokens": d_tok,
                    "dynamic_draft": args.dynamic_draft,
                    "sustained_decode_tps": sustained_tps,
                    "peak_decode_tps": round(peak_tps, 2),
                    "total_tokens": tot_gen,
                    "peak_vram_gb": peak_vram,
                    "maxrss_gib": maxrss,
                    "telemetry": tel,
                    "runs": runs,
                }
                results["sweeps"].append(row)
                print(
                    f"[tau={tau:.2f} MTP={d_tok}] sustained={sustained_tps:.2f} tok/s "
                    f"peak={peak_tps:.2f} tok/s | vram_hit={tel['vram_hit_rate_pct']}% "
                    f"skip={tel['skip_rate_total_pct']}% | VRAM={peak_vram} GB RSS={maxrss} GiB",
                    flush=True,
                )

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"[bench] Saved results -> {out_path}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
