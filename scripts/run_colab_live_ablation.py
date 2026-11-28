"""Standalone dual-model OpenAI-compatible server + 4-arm live LLM ablation runner for Colab GPUs.

Serves:
  - Fixed coding proposer (`Qwen/Qwen2.5-Coder-7B-Instruct`, bfloat16) with dynamic micro-batching
    and closing-fence early stopping.
  - Distinct-family adversarial soundness auditor (`HuggingFaceTB/SmolLM2-1.7B-Instruct`, bfloat16)
    paired with the deterministic contract-derived differential verifier.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

PROPOSER_MODEL = os.environ.get("PROPOSER_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
AUDITOR_MODEL = os.environ.get("AUDITOR_MODEL", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
PORT = int(os.environ.get("LIVE_SERVER_PORT", "8000"))
SEEDS = int(os.environ.get("LIVE_SEEDS", "2"))
STEPS = int(os.environ.get("LIVE_STEPS", "6"))
WORKERS = int(os.environ.get("LIVE_WORKERS", "8"))
MAX_TOKENS = int(os.environ.get("LIVE_MAX_TOKENS", "1200"))
TEMPERATURE = float(os.environ.get("LIVE_TEMPERATURE", "0.55"))
OUT_PREFIX = os.environ.get("LIVE_OUT_PREFIX", "/content/live_llm_ablation")
REPO_DIR = os.environ.get("LIVE_REPO_DIR", "/content/harness-engineering")


class AllClosedFenceStopping(StoppingCriteria):
    """Stop batched generation once every sequence hits EOS/PAD or closes its Python code block."""

    def __init__(self, tokenizer, in_len: int, eos_id: int, pad_id: int) -> None:
        self.tok = tokenizer
        self.in_len = in_len
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.done: list[bool] | None = None
        self.steps = 0

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        self.steps += 1
        if self.steps < 32 or (self.steps % 12 != 0):
            return False
        bs = input_ids.shape[0]
        if self.done is None:
            self.done = [False] * bs
        for i in range(bs):
            if self.done[i]:
                continue
            seq = input_ids[i, self.in_len :]
            last_id = int(seq[-1].item())
            if last_id == self.eos_id or last_id == self.pad_id:
                self.done[i] = True
                continue
            txt = self.tok.decode(seq, skip_special_tokens=True)
            if txt.count("```") >= 2:
                self.done[i] = True
        return all(self.done)


def main() -> int:
    t0 = time.perf_counter()
    print(f"[server] Loading proposer {PROPOSER_MODEL} (bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(PROPOSER_MODEL, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        PROPOSER_MODEL, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    print(
        f"[server] Loaded proposer in {time.perf_counter() - t0:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated() / 1024**3:.2f} GB",
        flush=True,
    )

    t1 = time.perf_counter()
    print(f"[server] Loading cross-family auditor {AUDITOR_MODEL} (bf16)...", flush=True)
    atok = AutoTokenizer.from_pretrained(AUDITOR_MODEL, padding_side="left")
    if atok.pad_token is None:
        atok.pad_token = atok.eos_token
    amodel = AutoModelForCausalLM.from_pretrained(
        AUDITOR_MODEL, dtype=torch.bfloat16, device_map="cuda"
    )
    amodel.eval()
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    free_vram_gb = total_vram_gb - (torch.cuda.memory_allocated() / (1024**3))
    print(
        f"[server] GPU={torch.cuda.get_device_name(0)} ({total_vram_gb:.1f} GB VRAM, {free_vram_gb:.1f} GB free) | "
        f"Loaded auditor in {time.perf_counter() - t1:.1f}s | "
        f"Total VRAM={torch.cuda.memory_allocated() / 1024**3:.2f} GB",
        flush=True,
    )

    gpu_lock = threading.Lock()
    proposer_q: queue.Queue = queue.Queue()
    max_batch = 8
    batch_wait_s = 0.30
    stats = {"proposer_reqs": 0, "proposer_batches": 0, "proposer_tokens": 0, "auditor_reqs": 0}

    def run_sub_batch(sub: list[dict]) -> None:
        prompts = [
            tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
            for item in sub
        ]
        max_new = min(MAX_TOKENS, max(int(item["max_tokens"]) for item in sub))
        temp = float(sub[0]["temperature"])
        seed = sub[0].get("seed")
        ts = time.perf_counter()
        with gpu_lock:
            inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda")
            in_len = inputs["input_ids"].shape[1]
            if seed is not None:
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
            stopper = StoppingCriteriaList(
                [AllClosedFenceStopping(tok, in_len, tok.eos_token_id, tok.pad_token_id)]
            )
            gen_kwargs = dict(
                max_new_tokens=max_new,
                do_sample=(temp > 0),
                temperature=max(temp, 1e-5),
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                stopping_criteria=stopper,
            )
            with torch.inference_mode():
                try:
                    out = model.generate(**inputs, logits_to_keep=1, **gen_kwargs)
                except TypeError:
                    out = model.generate(**inputs, **gen_kwargs)
            texts = []
            batch_toks = 0
            steps_gen = out.shape[1] - in_len
            for i in range(len(sub)):
                seq = out[i][in_len:]
                valid = (seq != tok.eos_token_id) & (seq != tok.pad_token_id)
                batch_toks += int(valid.sum().item())
                texts.append(tok.decode(seq, skip_special_tokens=True))
            del inputs, out
            torch.cuda.empty_cache()
        dt = time.perf_counter() - ts
        stats["proposer_reqs"] += len(sub)
        stats["proposer_batches"] += 1
        stats["proposer_tokens"] += batch_toks
        print(
            f"[gpu-batch #{stats['proposer_batches']}] bs={len(sub)} in_len={in_len} "
            f"steps={steps_gen} toks={batch_toks} dt={dt:.1f}s "
            f"({batch_toks / max(dt, 1e-3):.1f} agg tok/s) reqs={stats['proposer_reqs']} "
            f"peak_gb={torch.cuda.max_memory_allocated() / 1024**3:.2f}",
            flush=True,
        )
        for item, txt in zip(sub, texts):
            item["result"] = txt
            item["event"].set()

    def proposer_batch_loop() -> None:
        while True:
            first = proposer_q.get()
            if first is None:
                break
            batch = [first]
            deadline = time.perf_counter() + batch_wait_s
            while len(batch) < max_batch:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    nxt = proposer_q.get(timeout=rem)
                    if nxt is None:
                        break
                    batch.append(nxt)
                except queue.Empty:
                    break
            try:
                max_chars = max(sum(len(m["content"]) for m in it["messages"]) for it in batch)
                chunk_sz = 4 if (free_vram_gb < 8.0 and max_chars > 4200) else max_batch
                for idx in range(0, len(batch), chunk_sz):
                    run_sub_batch(batch[idx : idx + chunk_sz])
            except Exception as exc:
                print(f"[gpu-batch ERROR] {type(exc).__name__}: {exc}", flush=True)
                for item in batch:
                    if not item["event"].is_set():
                        item["error"] = f"{type(exc).__name__}: {exc}"
                        item["event"].set()

    def run_auditor(messages: list[dict], max_tokens: int, temperature: float) -> str:
        prompt = atok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ts = time.perf_counter()
        with gpu_lock:
            inputs = atok([prompt], return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out = amodel.generate(
                    **inputs,
                    max_new_tokens=min(320, int(max_tokens)),
                    do_sample=(temperature > 0),
                    temperature=max(float(temperature), 1e-5),
                    pad_token_id=atok.pad_token_id,
                )
            seq = out[0][inputs["input_ids"].shape[1] :]
            txt = atok.decode(seq, skip_special_tokens=True)
            del inputs, out
            torch.cuda.empty_cache()
        stats["auditor_reqs"] += 1
        print(
            f"[auditor #{stats['auditor_reqs']}] dt={time.perf_counter() - ts:.1f}s chars={len(txt)}",
            flush=True,
        )
        return txt

    threading.Thread(target=proposer_batch_loop, daemon=True).start()

    class DualModelOpenAIHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.endswith("/models"):
                payload = json.dumps(
                    {"data": [{"id": PROPOSER_MODEL}, {"id": AUDITOR_MODEL}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            req_model = req.get("model", PROPOSER_MODEL)
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens", MAX_TOKENS))
            temperature = float(req.get("temperature", TEMPERATURE))
            seed = req.get("seed")

            if req_model == AUDITOR_MODEL:
                text = run_auditor(messages, max_tokens, temperature)
            else:
                ev = threading.Event()
                item = {
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "seed": seed,
                    "event": ev,
                }
                proposer_q.put(item)
                ev.wait()
                if "error" in item:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(item["error"].encode("utf-8"))
                    return
                text = item["result"]

            resp = json.dumps(
                {
                    "id": "colab-live",
                    "object": "chat.completion",
                    "model": req_model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}}],
                }
            ).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            except (BrokenPipeError, ConnectionResetError):
                return None

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return None

    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), DualModelOpenAIHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
        print("[server] READY:", r.read().decode(), flush=True)

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "src.harness.ablation",
        "--proposer",
        "openai",
        "--base-url",
        f"http://127.0.0.1:{PORT}/v1",
        "--model",
        PROPOSER_MODEL,
        "--auditor-base-url",
        f"http://127.0.0.1:{PORT}/v1",
        "--auditor-model",
        AUDITOR_MODEL,
        "--tasks",
        "noisy_latency_tuning,hash_dedup_engine,fast_expression_eval",
        "--timing",
        "wall",
        "--seeds",
        str(SEEDS),
        "--steps",
        str(STEPS),
        "--temperature",
        str(TEMPERATURE),
        "--max-tokens",
        str(MAX_TOKENS),
        "--workers",
        str(WORKERS),
        "--out",
        f"{OUT_PREFIX}.json",
        "--md-out",
        f"{OUT_PREFIX}.md",
        "--svg-out",
        f"{OUT_PREFIX}.svg",
        "--artifacts-dir",
        "/content/live_epistemic_artifacts",
    ]
    print("[ablation] Launching:", " ".join(cmd), flush=True)
    t_start = time.perf_counter()
    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(20.0):
            elapsed = time.perf_counter() - t_start
            print(
                f"[heartbeat] elapsed={elapsed:.0f}s reqs={stats['proposer_reqs']} "
                f"batches={stats['proposer_batches']} audits={stats['auditor_reqs']}",
                flush=True,
            )

    threading.Thread(target=_heartbeat, daemon=True).start()
    proc = subprocess.Popen(
        cmd,
        cwd=REPO_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    stop_hb.set()
    wall_s = time.perf_counter() - t_start
    print(f"\n[ablation] DONE rc={rc} wall_s={wall_s:.1f} stats={stats}", flush=True)
    with open("/content/live_run.done", "w", encoding="utf-8") as f:
        f.write(f"rc={rc} wall_s={wall_s:.1f}\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
