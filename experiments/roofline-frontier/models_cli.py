"""Zero-API-spend local command-line interface (CLI) wrappers for the five frontier checkpoints.

Every call is archived under results/raw_transcripts/<phase>/<model>/<task>/<tag>/ with the raw
prompt, raw stdout and stderr, the extracted response text, the extracted candidate file, the model
ID, a UTC timestamp and SHA-256 hashes of each artifact.

The Gemini wrapper keeps the real HOME and environment untouched (no sandbox-exec, no fake HOME),
because the agy CLI reads its sign-in state from the real home directory.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "results" / "raw_transcripts"
SCRATCH = ROOT / "results" / "scratch"


@dataclass(frozen=True)
class ModelCli:
    model_id: str
    family: str
    prompt_via: str  # "arg" or "stdin"
    build: Callable[[str], list]


MODELS: dict[str, ModelCli] = {
    "gemini-4-carbon-high": ModelCli(
        "gemini-4-carbon-high", "gemini", "arg",
        lambda prompt: ["agy", f"-p={prompt}", "--model", "gemini-4-carbon-high", "--output-format", "json",
                        "--disable-slash-commands"]),
    "gemini-4-neon-xhigh": ModelCli(
        "gemini-4-neon-xhigh", "gemini", "arg",
        lambda prompt: ["agy", f"-p={prompt}", "--model", "gemini-4-neon-xhigh", "--output-format", "json",
                        "--disable-slash-commands"]),
    "gemini-4-hydrogen-xhigh": ModelCli(
        "gemini-4-hydrogen-xhigh", "gemini", "arg",
        lambda prompt: ["agy", f"-p={prompt}", "--model", "gemini-4-hydrogen-xhigh", "--output-format", "json",
                        "--disable-slash-commands"]),
    "gemini-4-argon-high": ModelCli(
        "gemini-4-argon-high", "gemini", "arg",
        lambda prompt: ["agy", f"-p={prompt}", "--model", "gemini-4-argon-high", "--output-format", "json",
                        "--disable-slash-commands"]),
    "claude-fable-5-2": ModelCli(
        "claude-fable-5-2", "claude", "stdin",
        lambda prompt: ["claude", "-p", "--model", "fable", "--effort", "high", "--output-format", "json",
                        "--no-session-persistence", "--setting-sources", "", "--tools", "",
                        "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}']),
    "claude-opus-5-5": ModelCli(
        "claude-opus-5-5", "claude", "stdin",
        lambda prompt: ["claude", "-p", "--model", "opus", "--effort", "high", "--output-format", "json",
                        "--no-session-persistence", "--setting-sources", "", "--tools", "",
                        "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}']),
    "gpt-6.2-sol": ModelCli(
        "gpt-6.2-sol", "gpt", "stdin",
        lambda prompt: ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                        "--sandbox", "read-only", "-c", "project_doc_max_bytes=0",
                        "-c", 'model_reasoning_effort="xhigh"', "-m", "gpt-6.2-sol", "--json", "-"]),
    "gpt-6.2-astra": ModelCli(
        "gpt-6.2-astra", "gpt", "stdin",
        lambda prompt: ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                        "--sandbox", "read-only", "-c", "project_doc_max_bytes=0",
                        "-c", 'model_reasoning_effort="xhigh"', "-m", "gpt-6.2-astra", "--json", "-"]),
}

PHASE2_FAMILIES = ("gemini-4-hydrogen-xhigh", "claude-fable-5-2", "gpt-6.2-sol")


def sha256(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------------------------
# Response and code extraction
# ---------------------------------------------------------------------------------------------

_TEXT_KEYS = ("result", "response", "text", "content", "output", "message", "last_agent_message")


def _collect_strings(node, out: list, key: str | None = None):
    if isinstance(node, str):
        out.append((key, node))
    elif isinstance(node, dict):
        for k, v in node.items():
            _collect_strings(v, out, k)
    elif isinstance(node, list):
        for v in node:
            _collect_strings(v, out, key)


def extract_response_text(stdout: str) -> str:
    """Pull the assistant's final text out of JSON or JSON Lines CLI output. Falls back to raw stdout."""
    docs = []
    stripped = stdout.strip()
    try:
        docs.append(json.loads(stripped))
    except (json.JSONDecodeError, ValueError):
        for line in stripped.splitlines():
            line = line.strip()
            if line.startswith("{") or line.startswith("["):
                try:
                    docs.append(json.loads(line))
                except (json.JSONDecodeError, ValueError):
                    continue
    strings: list = []
    for d in docs:
        _collect_strings(d, strings)
    texts = [s for k, s in strings if k in _TEXT_KEYS or k is None]
    with_code = [s for s in texts if "ModelNew" in s]
    if with_code:
        return with_code[-1]
    if texts:
        return max(texts, key=len)
    return stdout


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+\-]*)[^\n]*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str | None:
    """Return the Python module that defines ModelNew. Prefers the last fenced block that parses."""
    blocks = [(lang.lower(), body) for lang, body in _FENCE.findall(text)]
    candidates = [b for lang, b in blocks if "class ModelNew" in b and lang in ("", "python", "py", "python3")]
    candidates += [b for lang, b in blocks if "class ModelNew" in b and b not in candidates]
    for body in reversed(candidates):
        try:
            ast.parse(body)
            return body.strip() + "\n"
        except SyntaxError:
            continue
    if "class ModelNew" in text and "```" not in text:
        start = min([i for i in (text.find("import "), text.find("from ")) if i >= 0] or [0])
        body = text[start:]
        try:
            ast.parse(body)
            return body.strip() + "\n"
        except SyntaxError:
            return None
    return None


def classify_candidate(code: str | None) -> dict:
    """Light AST classification at extraction time. The binding gate is tasks.static_audit."""
    if code is None:
        return {"parse_ok": False, "has_model_new": False, "kernel_kind": None}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"parse_ok": False, "has_model_new": False, "kernel_kind": "unparseable"}
    from tasks import detect_kernel_kind
    has_cls = any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in ast.walk(tree))
    return {"parse_ok": True, "has_model_new": has_cls, "kernel_kind": detect_kernel_kind(code)}


# ---------------------------------------------------------------------------------------------
# Invocation and archival
# ---------------------------------------------------------------------------------------------

def default_runner(argv: list, stdin: str | None, cwd: Path, timeout: int) -> tuple[int, str, str]:
    proc = subprocess.run(argv, input=stdin, capture_output=True, text=True, cwd=str(cwd), timeout=timeout,
                          env=os.environ.copy())
    return proc.returncode, proc.stdout, proc.stderr


def archive_dir(phase: str, model_id: str, task_id: str, tag: str, raw_root: Path = RAW) -> Path:
    return raw_root / phase / model_id / task_id / tag


def invoke(model_id: str, prompt: str, *, phase: str, task_id: str, tag: str, timeout: int = 1800,
           runner: Callable = default_runner, raw_root: Path = RAW) -> dict:
    cli = MODELS[model_id]
    out_dir = archive_dir(phase, model_id, task_id, tag, raw_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = (raw_root.parent / "scratch" / phase / model_id / task_id / tag)
    work.mkdir(parents=True, exist_ok=True)
    argv = cli.build(prompt)
    stdin = prompt if cli.prompt_via == "stdin" else None
    started = utc_now()
    t0 = time.time()
    try:
        rc, stdout, stderr = runner(argv, stdin, work, timeout)
    except subprocess.TimeoutExpired as exc:
        rc, stdout, stderr = -9, (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""), \
            f"timeout after {timeout} s"
    except FileNotFoundError as exc:
        rc, stdout, stderr = -127, "", f"CLI not found: {exc}"
    elapsed = time.time() - t0
    response = extract_response_text(stdout)
    code = extract_code(response) or extract_code(stdout)
    files = {"prompt.txt": prompt, "stdout.txt": stdout, "stderr.txt": stderr, "response.txt": response}
    if code is not None:
        files["candidate.py"] = code
    for name, content in files.items():
        (out_dir / name).write_text(content)
    redacted_argv = [a if prompt not in a else f"<prompt sha256={sha256(prompt)}>" for a in argv]
    meta = {
        "model_id": model_id, "phase": phase, "task_id": task_id, "tag": tag, "started_utc": started,
        "finished_utc": utc_now(), "elapsed_s": round(elapsed, 2), "returncode": rc, "argv": redacted_argv,
        "prompt_via": cli.prompt_via, "sha256": {name: sha256(c) for name, c in files.items()},
        "extracted": code is not None, "classification": classify_candidate(code),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return {"meta": meta, "code": code, "dir": str(out_dir), "candidate_path": str(out_dir / "candidate.py") if code else None}
