"""
One-time 4KB-Aligned Contiguous Packed Expert Store Builder & Verifier for TierMoE-EXL3.

Packs all `(layer, expert)` EXL3 quantized weights in exact VRAM-slab byte layout into a single
4KB-aligned binary file (`experts_packed_4k.bin`) plus JSON manifest (`experts_packed_4k.bin.json`).
At inference time, every NVMe cold miss is served by ONE `O_DIRECT` `os.preadv()` straight into a
4KB-aligned CUDA page-locked (`pin_memory=True`) host buffer with ZERO OS Page Cache pollution and
ZERO intermediate CPU copy.

Example:
    python -m tiermoe.pack --model-dir /path/to/exl3-model --verify-samples 32
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import random
import time
from pathlib import Path

import torch

from .pinned_l2_index import EXL3PinnedL2Index


def verify_packed_store(
    idx: EXL3PinnedL2Index,
    bin_path: Path,
    layer_offsets: dict[str, int],
    layer_aligned_bytes: dict[str, int],
    num_samples: int = 32,
    seed: int = 2026,
) -> None:
    """Bit-exact O_DIRECT verification against source safetensors shards (works on CPU or GPU)."""
    if num_samples <= 0:
        return
    max_ab = max(layer_aligned_bytes.values())
    mm = mmap.mmap(-1, max_ab)
    ref_buf = torch.empty((max_ab,), dtype=torch.uint8)
    fd = os.open(str(bin_path), os.O_RDONLY | getattr(os, "O_DIRECT", 0))
    try:
        rng = random.Random(seed)
        mv = memoryview(mm)
        for _ in range(num_samples):
            l_idx = rng.randrange(0, idx.num_layers)
            e_idx = rng.randrange(0, idx.num_experts)
            pb = idx.layer_expert_bytes[l_idx]
            ab = layer_aligned_bytes[str(l_idx)]
            off = layer_offsets[str(l_idx)] + e_idx * ab
            got = 0
            while got < ab:
                r = os.preadv(fd, [mv[got:ab]], off + got)
                if r <= 0:
                    raise RuntimeError(f"Short O_DIRECT read at L{l_idx} E{e_idx} (got {got}/{ab})")
                got += r
            idx._read_disk_into_packed_buf(l_idx, e_idx, ref_buf[:pb])
            if bytes(mv[:pb]) != ref_buf[:pb].numpy().tobytes():
                raise AssertionError(f"Bit-exact mismatch at layer={l_idx}, expert={e_idx}")
        del mv
    finally:
        os.close(fd)
        mm.close()
    print(f"[tiermoe.pack] BIT-EXACT O_DIRECT VERIFICATION: {num_samples}/{num_samples} PASS!", flush=True)


def pack_model_experts(
    model_dir: Path,
    out_name: str = "experts_packed_4k.bin",
    num_workers: int = 8,
    verify_samples: int = 32,
    verify_only: bool = False,
) -> Path:
    bin_path = model_dir / out_name
    meta_path = model_dir / f"{out_name}.json"

    t0 = time.perf_counter()
    idx = EXL3PinnedL2Index(
        model_dir=model_dir,
        num_workers=max(1, num_workers),
        use_odirect=True,
        ram_cache_gb=0.0,
        pinned_hot_gb=0.0,
    )
    try:
        layer_offsets: dict[str, int] = {}
        layer_packed_bytes: dict[str, int] = {}
        layer_aligned_bytes: dict[str, int] = {}
        cur_off = 0
        for l_idx in range(idx.num_layers):
            pb = idx.layer_expert_bytes[l_idx]
            ab = ((pb + 4095) // 4096) * 4096
            layer_offsets[str(l_idx)] = cur_off
            layer_packed_bytes[str(l_idx)] = pb
            layer_aligned_bytes[str(l_idx)] = ab
            cur_off += ab * idx.num_experts

        if verify_only:
            if not bin_path.exists():
                raise FileNotFoundError(f"Packed store not found: {bin_path}")
            actual_sz = bin_path.stat().st_size
            if actual_sz != cur_off:
                raise AssertionError(f"Size mismatch: {actual_sz} != expected {cur_off}")
        else:
            print(
                f"[tiermoe.pack] Packing {idx.num_layers}L x {idx.num_experts}E -> {bin_path} "
                f"({cur_off / 1e9:.2f} GB, 4KB-aligned)...",
                flush=True,
            )
            tmp_path = bin_path.with_suffix(".bin.tmp")
            with open(tmp_path, "wb", buffering=16 * 1024 * 1024) as f_out:
                for l_idx in range(idx.num_layers):
                    pb = idx.layer_expert_bytes[l_idx]
                    ab = ((pb + 4095) // 4096) * 4096
                    pad_bytes = b"\x00" * (ab - pb)
                    for e0 in range(0, idx.num_experts, 32):
                        e1 = min(idx.num_experts, e0 + 32)
                        bufs = [torch.empty((pb,), dtype=torch.uint8) for _ in range(e1 - e0)]
                        futs = [
                            idx._executor.submit(idx._read_disk_into_packed_buf, l_idx, e, bufs[i])
                            for i, e in enumerate(range(e0, e1))
                        ]
                        for fut in futs:
                            fut.result()
                        for b in bufs:
                            f_out.write(memoryview(b.numpy()))
                            if pad_bytes:
                                f_out.write(pad_bytes)
                    if (l_idx + 1) % 8 == 0 or l_idx == idx.num_layers - 1:
                        dt = time.perf_counter() - t0
                        done_gb = (layer_offsets[str(l_idx)] + ab * idx.num_experts) / 1e9
                        print(
                            f"  [tiermoe.pack] layer {l_idx + 1:02d}/{idx.num_layers} | "
                            f"{done_gb:.1f} GB in {dt:.1f}s ({done_gb / max(dt, 1e-6):.2f} GB/s)",
                            flush=True,
                        )
                f_out.flush()
                os.fsync(f_out.fileno())
            os.replace(tmp_path, bin_path)

        verify_packed_store(
            idx=idx,
            bin_path=bin_path,
            layer_offsets=layer_offsets,
            layer_aligned_bytes=layer_aligned_bytes,
            num_samples=verify_samples,
        )

        meta = {
            "version": 1,
            "num_layers": idx.num_layers,
            "num_experts": idx.num_experts,
            "total_bytes": cur_off,
            "layer_offsets": layer_offsets,
            "layer_packed_bytes": layer_packed_bytes,
            "layer_aligned_bytes": layer_aligned_bytes,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[tiermoe.pack] COMPLETE in {time.perf_counter() - t0:.1f}s -> {bin_path} & {meta_path}",
            flush=True,
        )
        return bin_path
    finally:
        idx.close()


def main():
    parser = argparse.ArgumentParser(
        description="Build & verify a 4KB-aligned direct-to-pinned NVMe expert store for EXL3 MoE models."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to local EXL3 quantized MoE model directory containing safetensors shards.",
    )
    parser.add_argument("--out-name", default="experts_packed_4k.bin", help="Output binary filename.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel reader threads during packing.")
    parser.add_argument("--verify-samples", type=int, default=32, help="Random experts to bit-exact verify.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip packing and only bit-exact verify an existing packed file + regenerate manifest.",
    )
    args = parser.parse_args()
    pack_model_experts(
        model_dir=Path(args.model_dir),
        out_name=args.out_name,
        num_workers=args.workers,
        verify_samples=args.verify_samples,
        verify_only=args.verify_only,
    )


if __name__ == "__main__":
    main()
