"""
Production OpenAI-Compatible API Server for DeepSeek-V4.1-Flash 2.25bpw (748B)
Powered by Route-1 v5.4 Strictly Bit-Exact Lossless Engine (0% Expert Skip) on Single RTX 4090 (48 GB).

Endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (streaming SSE & non-streaming, native <think> -> reasoning_content + content)
  - POST /v1/completions       (streaming SSE & non-streaming)

Engine configuration:
  - 0% skip bit-exact lossless (Track A, nvme_skip_tau=0.0)
  - 4KB-aligned direct-to-pinned O_DIRECT NVMe store (`experts_packed_4k.bin`)
  - 40 GB Pure-Pinned Exclusive Victim-Cache L2 (`MaxRSS ~46 GiB`, 97.8% combined hit rate)
  - 128K (131,072) Q4 DSA KV cache with multi-turn KV prefix reuse
  - MTP speculative decoding (`num_draft_tokens=6, dynamic_draft_tokens=True`)
  - Graceful shutdown (`SIGTERM`/`SIGINT` cleanly unpins host RAM via `engine.close()`)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import resource
import signal
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import jinja2
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from exllamav3 import ArgmaxSampler, Cache, ComboSampler, Config, Generator, Job, Model, Tokenizer
from exllamav3.cache import CacheLayer_quant

from .engine import V5EngineConfig, V5LowRamMoEEngine


MODEL_ID = "deepseek-v4.1-flash-2.25bpw"


# ---------------------------------------------------------------------------
# Official DeepSeek-V4.1 Chat Template Renderer (Multi-Turn + Thinking + Tools)
# ---------------------------------------------------------------------------
def build_multiturn_renderer(model_dir: Path):
    tpl_path = model_dir / "chat_template.jinja"
    env = jinja2.Environment(
        trim_blocks=False,
        lstrip_blocks=False,
        extensions=["jinja2.ext.do"],
    )
    env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)

    def _raise_exc(msg):
        raise RuntimeError(msg)

    env.globals["raise_exception"] = _raise_exc
    tpl = env.from_string(tpl_path.read_text(encoding="utf-8"))

    def render(
        messages: List[Dict[str, Any]],
        thinking_mode: str = "thinking",
        reasoning_effort: Union[str, int] = "medium",
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        clean_msgs = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if content is None:
                content = ""
            # Normalize OpenAI content blocks if list
            if isinstance(content, list):
                parts = []
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "text":
                        parts.append(b.get("text", ""))
                    elif isinstance(b, str):
                        parts.append(b)
                content = "\n".join(parts)
            item = dict(m)
            item["role"] = role
            item["content"] = content
            clean_msgs.append(item)
        return tpl.render(
            messages=clean_msgs,
            add_generation_prompt=True,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            drop_thinking=True,
            tools=tools,
        )

    return render


# ---------------------------------------------------------------------------
# Global Inference Runtime (Single-GPU Serialized with Prefix KV Reuse)
# ---------------------------------------------------------------------------
class LosslessV54Runtime:
    def __init__(self, args):
        self.args = args
        self.model_dir = Path(args.model_dir)
        self.render_chat = build_multiturn_renderer(self.model_dir)
        self.lock = threading.Lock()
        self.closed = False

        eng_cfg = V5EngineConfig(
            vram_expert_budget_gb=args.vram_expert_gb,
            ram_cache_gb=args.ram_gb,
            pingpong_batch_slots=16,
            num_io_workers=8,
            hot_profile_path=args.hot_profile or None,
            enable_lookahead=False,
            nvme_skip_tau=args.nvme_skip_tau,
            nvme_min_keep=4,
            protect_first_layers=6,
            protect_last_layers=5,
            renorm_pruned=False,
            tinylfu_ratio=0.0,
            profile_stages=False,
        )
        self.engine = V5LowRamMoEEngine(self.model_dir, eng_cfg)
        self.engine.install()

        t0 = time.perf_counter()
        self.cfg = Config.from_directory(str(self.model_dir))
        self.cfg.infer_params.ngram_ram = False
        self.max_context = ((args.max_context + 255) // 256) * 256

        self.model = Model.from_config(self.cfg)
        self.draft = Model.from_config(self.cfg, component="mtp")
        self.tokenizer = Tokenizer.from_config(self.cfg)

        def _load_cache(m):
            c = Cache(
                m,
                max_num_tokens=self.max_context,
                max_batch_size=1,
                max_history=8,
                layer_type=CacheLayer_quant,
                k_bits=4,
                v_bits=4,
            )
            m.load(device=torch.device("cuda:0"), progressbar=False)
            return c

        self.cache = _load_cache(self.model)
        self.dcache = _load_cache(self.draft)
        self.generator = Generator(
            model=self.model,
            tokenizer=self.tokenizer,
            cache=self.cache,
            draft_model=self.draft,
            draft_cache=self.dcache,
            num_draft_tokens=args.num_draft_tokens,
            dynamic_draft_tokens=args.dynamic_draft,
        )
        self.base_stops = list(
            set([self.tokenizer.eos_token_id] + list(getattr(self.cfg, "eos_token_id_list", []) or [])) - {None}
        )
        self.load_sec = round(time.perf_counter() - t0, 2)
        self.total_requests = 0
        self.total_gen_tokens = 0
        print(
            f"[v5.4 Lossless API READY] model={MODEL_ID} | load={self.load_sec}s | "
            f"max_ctx={self.max_context} | MTP={args.num_draft_tokens} (dyn={args.dynamic_draft}) | "
            f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB | "
            f"MaxRSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576:.2f} GiB",
            flush=True,
        )

    def make_sampler(
        self,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        frequency_penalty: float,
    ):
        if temperature <= 0.0:
            return ArgmaxSampler()
        return ComboSampler(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            rep_p=repetition_penalty,
            pres_p=presence_penalty,
            freq_p=frequency_penalty,
        )

    @torch.inference_mode()
    def run_job_into_queue(
        self,
        prompt_str: str,
        max_tokens: int,
        sampler,
        stop_strings: List[str],
        out_q: queue.Queue,
        cancel_ev: threading.Event,
    ):
        with self.lock:
            self.total_requests += 1
            try:
                input_ids = self.tokenizer.encode(prompt_str, add_bos=False, encode_special_tokens=True)
                prompt_tokens = int(input_ids.shape[-1])
                avail = self.max_context - prompt_tokens - 16
                if avail <= 0:
                    out_q.put(("error", f"Prompt length ({prompt_tokens}) exceeds max_context ({self.max_context})"))
                    return
                eff_max = min(max_tokens, avail)
                stops: List[Any] = list(self.base_stops) + [s for s in stop_strings if s]

                job = Job(
                    input_ids=input_ids,
                    max_new_tokens=eff_max,
                    stop_conditions=stops,
                    sampler=sampler,
                )
                self.generator.enqueue(job)

                t0 = time.perf_counter()
                t_first = None
                first_n = 0
                gen_tokens = 0
                finish_reason = "stop"

                while self.generator.num_remaining_jobs():
                    if cancel_ev.is_set():
                        try:
                            self.generator.cancel(job)
                        except Exception:
                            pass
                        finish_reason = "stop"
                        break
                    for res in self.generator.iterate():
                        if res.get("error"):
                            out_q.put(("error", str(res["error"])))
                            return
                        txt = res.get("text", "")
                        tids = res.get("token_ids")
                        n_tok = (
                            (int(tids.numel()) if hasattr(tids, "numel") else len(tids))
                            if tids is not None
                            else (1 if txt else 0)
                        )
                        if n_tok > 0 and t_first is None:
                            t_first = time.perf_counter()
                            first_n = n_tok
                        if txt:
                            out_q.put(("chunk", txt))
                        gen_tokens += n_tok
                        if res.get("eos"):
                            eos_r = str(res.get("eos_reason", ""))
                            if eos_r == "max_new_tokens":
                                finish_reason = "length"
                            else:
                                finish_reason = "stop"

                t1 = time.perf_counter()
                self.total_gen_tokens += gen_tokens
                ttft = (t_first - t0) if t_first else (t1 - t0)
                dec_sec = max(t1 - t_first, 1e-6) if t_first else 1e-6
                dec_tps = round(max(gen_tokens - first_n, 0) / dec_sec, 2)
                print(
                    f"[req #{self.total_requests}] prompt={prompt_tokens} gen={gen_tokens} "
                    f"ttft={ttft:.2f}s dec={dec_tps:.2f} tok/s finish={finish_reason}",
                    flush=True,
                )
                out_q.put((
                    "done",
                    {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": gen_tokens,
                        "total_tokens": prompt_tokens + gen_tokens,
                        "finish_reason": finish_reason,
                        "decode_tps": dec_tps,
                        "ttft_sec": round(ttft, 3),
                    },
                ))
            except Exception as e:
                out_q.put(("error", f"{type(e).__name__}: {e}"))

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                print("[v5.4 Lossless API] Gracefully closing engine & unpinning RAM...", flush=True)
                self.engine.close()
                print("[v5.4 Lossless API] Closed cleanly.", flush=True)


# ---------------------------------------------------------------------------
# Streaming <think> -> reasoning_content / content Splitter
# ---------------------------------------------------------------------------
class ThinkStreamSplitter:
    """Splits streamed output on the first `</think>` delimiter cleanly even across chunk boundaries."""

    def __init__(self, in_thinking: bool):
        self.in_thinking = in_thinking
        self.buf = ""
        self.tag = "</think>"

    def feed(self, text: str) -> List[tuple[str, str]]:
        if not self.in_thinking:
            return [("content", text)] if text else []
        self.buf += text
        idx = self.buf.find(self.tag)
        if idx >= 0:
            r_part = self.buf[:idx]
            c_part = self.buf[idx + len(self.tag) :].lstrip("\n")
            self.buf = ""
            self.in_thinking = False
            out = []
            if r_part:
                out.append(("reasoning_content", r_part))
            if c_part:
                out.append(("content", c_part))
            return out
        # Keep trailing len(tag)-1 chars buffered in case "</think>" splits across chunks
        keep = len(self.tag) - 1
        if len(self.buf) > keep:
            emit = self.buf[:-keep]
            self.buf = self.buf[-keep:]
            return [("reasoning_content", emit)]
        return []

    def flush(self) -> List[tuple[str, str]]:
        if not self.buf:
            return []
        kind = "reasoning_content" if self.in_thinking else "content"
        s = self.buf
        self.buf = ""
        return [(kind, s)]


# ---------------------------------------------------------------------------
# FastAPI App & Pydantic Schemas
# ---------------------------------------------------------------------------
class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = None
    top_p: float = 0.95
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    # Thinking controls (accepted top-level or inside chat_template_kwargs)
    enable_thinking: Optional[bool] = None
    thinking_mode: Optional[str] = None
    reasoning_effort: Optional[Union[str, int]] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None


class CompletionRequest(BaseModel):
    model: str = MODEL_ID
    prompt: Union[str, List[str]]
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    max_tokens: int = 2048
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None


RUNTIME: Optional[LosslessV54Runtime] = None
API_KEY: Optional[str] = None


def build_app(args) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        global RUNTIME, API_KEY
        API_KEY = args.api_key or None
        RUNTIME = LosslessV54Runtime(args)
        try:
            yield
        finally:
            if RUNTIME is not None:
                RUNTIME.close()

    app = FastAPI(title="DeepSeek-V4.1-Flash 2.25bpw Lossless v5.4 API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _check_auth(req: Request):
        if API_KEY:
            auth = req.headers.get("authorization", "")
            if auth != f"Bearer {API_KEY}":
                raise HTTPException(status_code=401, detail="Invalid API key")

    @app.get("/health")
    async def health():
        assert RUNTIME is not None
        return {
            "status": "ok",
            "model": MODEL_ID,
            "mode": "v5.4_strictly_lossless_0skip" if self.args.nvme_skip_tau <= 0.0 else f"v5.4_nvme_tail_tau{self.args.nvme_skip_tau}",
            "max_context": RUNTIME.max_context,
            "num_draft_tokens": RUNTIME.args.num_draft_tokens,
            "dynamic_draft": RUNTIME.args.dynamic_draft,
            "load_sec": RUNTIME.load_sec,
            "vram_alloc_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "maxrss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0, 2),
            "total_requests": RUNTIME.total_requests,
            "total_gen_tokens": RUNTIME.total_gen_tokens,
            "telemetry": RUNTIME.engine.telemetry_summary(),
        }

    @app.get("/v1/models")
    async def list_models(req: Request):
        _check_auth(req)
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "created": now,
                    "owned_by": "tiermoe-exl3",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest, req: Request):
        _check_auth(req)
        assert RUNTIME is not None

        ctk = body.chat_template_kwargs or {}
        t_mode = body.thinking_mode or ctk.get("thinking_mode")
        en_think = body.enable_thinking if body.enable_thinking is not None else ctk.get("enable_thinking")
        if t_mode is None:
            t_mode = "chat" if (en_think is not None and not en_think) else "thinking"
        effort = body.reasoning_effort or ctk.get("reasoning_effort") or "medium"

        try:
            prompt_str = RUNTIME.render_chat(
                messages=body.messages,
                thinking_mode=t_mode,
                reasoning_effort=effort,
                tools=body.tools,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Chat template error: {e}")

        is_thinking = (t_mode == "thinking")
        temp = body.temperature if body.temperature is not None else (0.6 if is_thinking else 0.7)
        max_toks = body.max_completion_tokens or body.max_tokens or 4096
        stop_list = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])

        sampler = RUNTIME.make_sampler(
            temperature=temp,
            top_p=body.top_p,
            top_k=body.top_k,
            min_p=body.min_p,
            repetition_penalty=body.repetition_penalty,
            presence_penalty=body.presence_penalty,
            frequency_penalty=body.frequency_penalty,
        )

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        out_q: queue.Queue = queue.Queue()
        cancel_ev = threading.Event()
        worker = threading.Thread(
            target=RUNTIME.run_job_into_queue,
            args=(prompt_str, max_toks, sampler, stop_list, out_q, cancel_ev),
            daemon=True,
        )
        worker.start()

        if body.stream:
            async def event_stream():
                splitter = ThinkStreamSplitter(in_thinking=is_thinking)
                # Initial role chunk
                init_chunk = {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model or MODEL_ID,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(init_chunk, ensure_ascii=False)}\n\n"
                try:
                    while True:
                        if await req.is_disconnected():
                            cancel_ev.set()
                            break
                        try:
                            kind, payload = out_q.get_nowait()
                        except queue.Empty:
                            await asyncio.sleep(0.005)
                            continue
                        if kind == "chunk":
                            for field_name, piece in splitter.feed(payload):
                                ch = {
                                    "id": comp_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": body.model or MODEL_ID,
                                    "choices": [{"index": 0, "delta": {field_name: piece}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                        elif kind == "done":
                            for field_name, piece in splitter.flush():
                                ch = {
                                    "id": comp_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": body.model or MODEL_ID,
                                    "choices": [{"index": 0, "delta": {field_name: piece}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                            end_ch = {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": body.model or MODEL_ID,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": payload["finish_reason"]}],
                                "usage": {
                                    "prompt_tokens": payload["prompt_tokens"],
                                    "completion_tokens": payload["completion_tokens"],
                                    "total_tokens": payload["total_tokens"],
                                },
                            }
                            yield f"data: {json.dumps(end_ch, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                        elif kind == "error":
                            err_ch = {"error": {"message": payload, "type": "server_error"}}
                            yield f"data: {json.dumps(err_ch, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                finally:
                    cancel_ev.set()

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        # Non-streaming response
        raw_parts: List[str] = []
        meta: Dict[str, Any] = {}
        while True:
            try:
                kind, payload = out_q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            if kind == "chunk":
                raw_parts.append(payload)
            elif kind == "done":
                meta = payload
                break
            elif kind == "error":
                raise HTTPException(status_code=500, detail=payload)

        full_text = "".join(raw_parts)
        reasoning_content = None
        content = full_text
        if is_thinking:
            if "</think>" in full_text:
                r_part, c_part = full_text.split("</think>", 1)
                reasoning_content = r_part.strip()
                content = c_part.strip()
            else:
                reasoning_content = full_text.strip()
                content = ""

        msg: Dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning_content is not None:
            msg["reasoning_content"] = reasoning_content

        return JSONResponse(
            {
                "id": comp_id,
                "object": "chat.completion",
                "created": created,
                "model": body.model or MODEL_ID,
                "choices": [{"index": 0, "message": msg, "finish_reason": meta.get("finish_reason", "stop")}],
                "usage": {
                    "prompt_tokens": meta.get("prompt_tokens", 0),
                    "completion_tokens": meta.get("completion_tokens", 0),
                    "total_tokens": meta.get("total_tokens", 0),
                },
                "timings": {
                    "ttft_sec": meta.get("ttft_sec", 0.0),
                    "decode_tps": meta.get("decode_tps", 0.0),
                },
            }
        )

    @app.post("/v1/completions")
    async def text_completions(body: CompletionRequest, req: Request):
        _check_auth(req)
        assert RUNTIME is not None
        prompt_str = body.prompt[0] if isinstance(body.prompt, list) else body.prompt
        stop_list = [body.stop] if isinstance(body.stop, str) else list(body.stop or [])
        sampler = RUNTIME.make_sampler(
            temperature=body.temperature,
            top_p=body.top_p,
            top_k=body.top_k,
            min_p=body.min_p,
            repetition_penalty=body.repetition_penalty,
            presence_penalty=body.presence_penalty,
            frequency_penalty=body.frequency_penalty,
        )
        comp_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        out_q: queue.Queue = queue.Queue()
        cancel_ev = threading.Event()
        threading.Thread(
            target=RUNTIME.run_job_into_queue,
            args=(prompt_str, body.max_tokens, sampler, stop_list, out_q, cancel_ev),
            daemon=True,
        ).start()

        if body.stream:
            async def sse():
                try:
                    while True:
                        if await req.is_disconnected():
                            cancel_ev.set()
                            break
                        try:
                            kind, payload = out_q.get_nowait()
                        except queue.Empty:
                            await asyncio.sleep(0.005)
                            continue
                        if kind == "chunk":
                            ch = {
                                "id": comp_id,
                                "object": "text_completion",
                                "created": created,
                                "model": body.model or MODEL_ID,
                                "choices": [{"index": 0, "text": payload, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                        elif kind == "done":
                            ch = {
                                "id": comp_id,
                                "object": "text_completion",
                                "created": created,
                                "model": body.model or MODEL_ID,
                                "choices": [{"index": 0, "text": "", "finish_reason": payload["finish_reason"]}],
                            }
                            yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                        elif kind == "error":
                            yield f"data: {json.dumps({'error': payload})}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                finally:
                    cancel_ev.set()

            return StreamingResponse(sse(), media_type="text/event-stream")

        parts = []
        meta = {}
        while True:
            try:
                kind, payload = out_q.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            if kind == "chunk":
                parts.append(payload)
            elif kind == "done":
                meta = payload
                break
            elif kind == "error":
                raise HTTPException(status_code=500, detail=payload)

        return JSONResponse(
            {
                "id": comp_id,
                "object": "text_completion",
                "created": created,
                "model": body.model or MODEL_ID,
                "choices": [{"index": 0, "text": "".join(parts), "finish_reason": meta.get("finish_reason", "stop")}],
                "usage": {
                    "prompt_tokens": meta.get("prompt_tokens", 0),
                    "completion_tokens": meta.get("completion_tokens", 0),
                    "total_tokens": meta.get("total_tokens", 0),
                },
            }
        )

    return app


def main():
    global MODEL_ID
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.environ.get("TIERMOE_MODEL_DIR", ""), help="Path to local EXL3 MoE model directory (or set TIERMOE_MODEL_DIR).")
    parser.add_argument("--model-id", default=MODEL_ID, help="Exposed OpenAI model identifier.")
    parser.add_argument("--hot-profile", default="", help="Optional JSON path for static hot-expert pre-warming.")
    parser.add_argument("--nvme-skip-tau", type=float, default=0.0, help="NVMe-only tail skip threshold (0.0 = strictly bit-exact lossless; 0.15 = near-lossless Track B).")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--vram-expert-gb", type=float, default=35.5)
    parser.add_argument("--ram-gb", type=float, default=40.0)
    parser.add_argument("--max-context", type=int, default=131072)
    parser.add_argument("--num-draft-tokens", type=int, default=6)
    parser.add_argument("--dynamic-draft", action="store_true", default=True)
    parser.add_argument("--api-key", default="")
    args = parser.parse_args()
    if not args.model_dir:
        parser.error("--model-dir is required (or set TIERMOE_MODEL_DIR).")
    MODEL_ID = args.model_id

    app = build_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=True)


if __name__ == "__main__":
    main()
