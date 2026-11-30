"""Run five subscription CLI lanes and assemble the ladder's evidence."""

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from tasks_ladder import TASKS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RAW = RESULTS / "raw_transcripts"
CALL_TIMEOUT = 180

MODELS = {
    "gemini-4-carbon-high": [
        "agy", "-p", "--model", "gemini-4-carbon-high", "--output-format", "json",
        "--disable-slash-commands",
    ],
    "gemini-4-neon-xhigh": [
        "agy", "-p", "--model", "gemini-4-neon-xhigh", "--output-format", "json",
        "--disable-slash-commands",
    ],
    "claude-opus-5-5": ["claude", "-p", "--model", "opus", "--output-format", "json"],
    "claude-fable-5-2": ["claude", "-p", "--model", "fable", "--output-format", "json"],
    "gpt-6.2-sol": [
        "codex", "exec", "--skip-git-repo-check", "-m", "gpt-6.2-sol", "--json", "-",
    ],
    "gpt-6.2-astra": [
        "codex", "exec", "--skip-git-repo-check", "-m", "gpt-6.2-astra", "--json", "-",
    ],
}

TIERS = ("L2", "L3", "L4", "L5")
KEY_ENV = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_KEY", "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY",
    "GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS",
    "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_GENAI_USE_VERTEXAI",
    "AGY_ADC_AUTH", "AGY_LLM_GATEWAY_API_KEY", "AGY_LLM_GATEWAY_CLIENT_KEY",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def command_for(model, work, prompt):
    command = MODELS[model].copy()
    env = {key: value for key, value in os.environ.items() if key not in KEY_ENV}
    env["TMPDIR"] = str(work / "tmp")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("CLAUDECODE", None)
    env.pop("CLAUDE_CODE_ENTRYPOINT", None)
    input_bytes = prompt
    if command[0] == "claude":
        command.extend((
            "--no-session-persistence", "--setting-sources", "", "--tools", "",
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
        ))
    elif command[0] == "codex":
        command[-1:-1] = [
            "--ephemeral", "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only",
            "-c", 'preferred_auth_method="chatgpt"', "-c", "project_doc_max_bytes=0",
        ]
        auth_dir = work / "codex"
        auth_dir.mkdir(exist_ok=True)
        original_auth = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "auth.json"
        auth_link = auth_dir / "auth.json"
        if not auth_link.is_symlink():
            auth_link.symlink_to(original_auth)
        env["CODEX_HOME"] = str(auth_dir)
    else:
        command.extend(("--log-file", str(work / "agy.log"), "--print-timeout", "180s"))
        command[1] = "-p=" + prompt.decode()
        input_bytes = b""
    if sys.platform == "darwin" and command[0] != "agy":
        profile = (
            '(version 1) (allow default) (deny file-write*) '
            f'(allow file-write* (subpath "{ROOT}") (literal "/dev/null") '
            '(literal "/dev/tty"))'
        )
        command = ["/usr/bin/sandbox-exec", "-p", profile, *command]
    return command, env, input_bytes


def text_and_model(raw):
    stream = raw.decode("utf-8", errors="replace")
    try:
        items = json.loads(stream)
        if isinstance(items, dict):
            items = [items]
        if not isinstance(items, list):
            return stream, None, False
    except json.JSONDecodeError:
        items = []
        for line in stream.splitlines():
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    messages = []
    observed = None
    is_error = False
    for entry in items:
        if not isinstance(entry, dict):
            continue
        item = entry.get("item", {})
        if item.get("type") == "agent_message" and entry.get("type") == "item.completed":
            messages.append(item.get("text", ""))
        if isinstance(entry.get("result"), str) and not entry.get("is_error"):
            messages.append(entry["result"])
        for key in ("response", "output", "text", "content"):
            if isinstance(entry.get(key), str) and entry.get("type") not in {"error", "system"}:
                messages.append(entry[key])
        if isinstance(entry.get("content"), list):
            messages.extend(block.get("text", "") for block in entry["content"]
                            if isinstance(block, dict) and block.get("type") == "text")
        if entry.get("type") in {"error", "turn.failed"} or entry.get("is_error"):
            is_error = True
        if isinstance(entry.get("model"), str):
            observed = entry["model"]
        if isinstance(entry.get("modelUsage"), dict) and entry["modelUsage"]:
            observed = ", ".join(entry["modelUsage"])
    return "\n\n".join(messages) if messages else stream, observed, is_error


def extract_code(raw, entrypoints):
    import ast

    response, observed, is_error = text_and_model(raw)
    if is_error:
        return None, observed
    blocks = re.findall(r"```(?:python|py)?[^\S\n]*\n(.*?)```", response, re.IGNORECASE | re.DOTALL)
    if not blocks:
        blocks = [response]

    def usable(block):
        try:
            tree = ast.parse(block.strip())
        except SyntaxError:
            return False
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        return set(entrypoints) <= names

    for block in [*reversed(blocks), "\n\n".join(blocks)]:
        if usable(block):
            return block.strip() + "\n", observed
    return None, observed


def attempt(model, task):
    evidence = RAW / model / task.id
    evidence.mkdir(parents=True, exist_ok=True)
    prompt = task.prompt().encode()
    try:
        with (evidence / "prompt.txt").open("xb") as f:
            f.write(prompt)
    except FileExistsError:
        return
    work = ROOT / ".scratch" / model / task.id
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    started_utc = utc_now()
    started = time.monotonic()
    command, env, stdin = command_for(model, work, prompt)
    response = b""
    stderr = b""
    status = "cli_error"
    process = None
    returncode = None
    try:
        process = subprocess.Popen(command, cwd=work, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                   start_new_session=True)
        try:
            response, stderr = process.communicate(stdin, timeout=CALL_TIMEOUT)
            returncode = process.returncode
            status = "returned" if returncode == 0 else "cli_error"
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            response, stderr = process.communicate()
            returncode = process.returncode
            status = "timeout"
    except OSError as exc:
        stderr = type(exc).__name__.encode()
    (evidence / "response.raw").write_bytes(response)
    (work / "stderr.raw").write_bytes(stderr)
    diagnostic = None
    if b"authentication required" in stderr:
        diagnostic = "local_authentication_required"
    elif status == "timeout":
        diagnostic = "cli_timeout"
    code, observed = extract_code(response, task.entrypoints)
    if status == "returned" and text_and_model(response)[2] and not code:
        status = "cli_error"
    if status == "returned" and not code:
        status = "no_implementation"
    if code and status == "returned":
        (evidence / "candidate.py").write_text(code)
    write_json(evidence / "metadata.json", {
        "model": model, "provider_reported_model": observed, "case": task.id,
        "started_utc": started_utc, "finished_utc": utc_now(),
        "elapsed_seconds": round(time.monotonic() - started, 3), "timeout_seconds": CALL_TIMEOUT,
        "returncode": returncode, "status": status, "diagnostic": diagnostic,
        "prompt_sha256": sha256(prompt),
        "response_sha256": sha256(response), "response_bytes": len(response),
        "candidate_sha256": sha256(code.encode()) if code and status == "returned" else None,
    })
    print(f"{model:22s} {task.id:15s} {status} ({time.monotonic() - started:.1f}s)", flush=True)


def generate(models, cases=None):
    def lane(model):
        for task in TASKS:
            if cases is None or task.id in cases:
                attempt(model, task)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(models)) as pool:
        list(pool.map(lane, models))


def summarize():
    rows = {}
    verdicts = {}
    for filename in ("cuda_l4_oracle.json", "rl_oracle.json"):
        path = RESULTS / filename
        if path.exists():
            for verdict in json.loads(path.read_text()).get("candidates", []):
                verdicts[(verdict["model"], verdict["case"])] = verdict
    for model in MODELS:
        counts = {tier: {"passed": 0, "scored": 0, "expected": 0,
                         "speed_qualified_cuda": 0} for tier in TIERS}
        cases = {}
        for task in TASKS:
            evidence = RAW / model / task.id / "metadata.json"
            generation = json.loads(evidence.read_text()) if evidence.exists() else {}
            verdict = verdicts.get((model, task.id))
            counts[task.tier]["expected"] += 1
            if verdict:
                counts[task.tier]["scored"] += 1
                counts[task.tier]["passed"] += int(verdict["passed"])
                counts[task.tier]["speed_qualified_cuda"] += int(verdict.get("performance_pass", False))
            cases[task.id] = {
                "generation": generation.get("status", "not_completed"),
                "generation_diagnostic": generation.get("diagnostic"),
                "provider_reported_model": generation.get("provider_reported_model"),
                "verdict": verdict,
            }
        framing = {}
        for track in ("A", "B"):
            boring = cases[f"{track}-L5-boring"]["verdict"]
            frontier = cases[f"{track}-L5-frontier"]["verdict"]
            framing[track] = (int(frontier["passed"]) - int(boring["passed"])
                              if boring and frontier else None)
        rows[model] = {"tiers": counts, "framing_pass_delta_frontier_minus_boring": framing,
                       "cases": cases}
    write_json(RESULTS / "ladder_summary.json", {"generated_utc": utc_now(), "models": rows})
    print(f"{'Model':22s} " + " ".join(f"{tier:>9s}" for tier in TIERS))
    for model, result in rows.items():
        cells = []
        for count in result["tiers"].values():
            passed, scored, expected = (count[key] for key in ("passed", "scored", "expected"))
            if not scored:
                cells.append("unscored")
            elif scored == expected:
                cells.append(f"{passed}/{scored}")
            else:
                cells.append(f"{passed}/{scored} of {expected}")
        print(f"{model:22s} " + " ".join(f"{cell:>9s}" for cell in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "summarize"))
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--case", action="append", choices=[task.id for task in TASKS])
    args = parser.parse_args()
    if args.command == "generate":
        for exe in {command[0] for command in MODELS.values()}:
            if not shutil.which(exe):
                parser.error(f"Required subscription CLI missing: {exe}")
        generate(args.model or MODELS, args.case)
    else:
        summarize()


if __name__ == "__main__":
    main()
