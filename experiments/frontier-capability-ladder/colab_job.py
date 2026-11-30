"""Stage one Colab job with the owned CLI state and verified teardown."""

import argparse
import base64
import gzip
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

from run_ladder import MODELS, RAW, RESULTS, ROOT, sha256, utc_now, write_json
from tasks_ladder import TASKS


CONFIG = "/tmp/colab-ladder.json"
LOCAL_EMPTY = "[colab] No active sessions."
SERVER_EMPTY = "[colab] No active sessions found on server."
COLAB_FILES = ("tasks_ladder.py", "colab_l4_verifier.py", "rl_oracle.py")
REMOTE_JOB = """\
import base64
import gzip
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

with TemporaryDirectory(prefix="ladder-batch-") as work:
    inputs = Path(work)
    with tarfile.open(fileobj=BytesIO(base64.b64decode(LADDER_INPUTS)), mode="r:gz") as archive:
        archive.extractall(inputs, filter="data")
    result = inputs / "results"
    try:
        argv = [sys.executable, "-u", str(inputs / "colab_l4_verifier.py"), "--manifest",
                str(inputs / "manifest.json"), "--output", str(result)]
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, argv)
    finally:
        for name in ("cuda_l4_oracle.json", "rl_oracle.json"):
            if (result / name).exists():
                raw = (result / name).read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                packed = base64.b64encode(gzip.compress(raw)).decode()
                print(f"LADDER_RESULT {name} {digest} {packed}", flush=True)
"""
RESULT_PREFIX = "LADDER_RESULT "
SITE_CUSTOMIZE = """\
# Keep Google Colab CLI operational logs inside this experiment.
import os

_original_expanduser = os.path.expanduser
_cli_state = os.environ["LADDER_COLAB_LOCAL_LOGS"]
_paths = {
    "~/.config/colab-cli": _cli_state,
    "~/.config/colab-cli/history": _cli_state + "/history",
    "~/.config/colab-cli/settings.json": _cli_state + "/settings.json",
}

def _ladder_expanduser(path):
    return _paths.get(path) or _original_expanduser(path)

os.path.expanduser = _ladder_expanduser
"""


def stage(work, rl_only=False):
    manifest = []
    for model in MODELS:
        for task in TASKS:
            if rl_only and task.track != "B":
                continue
            evidence = RAW / model / task.id
            metadata = json.loads((evidence / "metadata.json").read_text())
            for name in ("prompt", "response"):
                suffix = "txt" if name == "prompt" else "raw"
                if sha256((evidence / f"{name}.{suffix}").read_bytes()) != metadata[f"{name}_sha256"]:
                    raise RuntimeError(f"{name} hash mismatch for {model} {task.id}")
            row = {key: metadata[key] for key in ("model", "case", "status", "candidate_sha256")}
            if metadata["status"] == "returned":
                candidate = evidence / "candidate.py"
                if sha256(candidate.read_bytes()) != metadata["candidate_sha256"]:
                    raise RuntimeError(f"Candidate hash mismatch for {model} {task.id}")
                row["path"] = f"candidates/{model}/{task.id}.py"
            manifest.append(row)
    write_json(work / "manifest.json", manifest)
    with tarfile.open(work / "inputs.tar.gz", "w:gz") as archive:
        for name in COLAB_FILES:
            archive.add(ROOT / name, arcname=name)
        archive.add(work / "manifest.json", arcname="manifest.json")
        for row in manifest:
            if "path" in row:
                candidate = RAW / row["model"] / row["case"] / "candidate.py"
                archive.add(candidate, arcname=row["path"])
    packet = base64.b64encode((work / "inputs.tar.gz").read_bytes()).decode()
    (work / "remote_job.py").write_text(f"LADDER_INPUTS = {packet!r}\n" + REMOTE_JOB)
    return manifest


def colab_env(work):
    logs = work / "client"
    logs.mkdir(exist_ok=True)
    (logs / "sitecustomize.py").write_text(SITE_CUSTOMIZE)
    binary = Path.home() / ".local" / "bin" / "colab"
    if not binary.is_file():
        raise RuntimeError("Installed Google Colab CLI not found")
    env = os.environ.copy()
    env.update({"LADDER_COLAB": str(binary), "LADDER_COLAB_LOCAL_LOGS": str(logs),
                "PYTHONPATH": str(logs), "PYTHONDONTWRITEBYTECODE": "1"})
    return env


def cli(env, operation):
    return subprocess.run([env["LADDER_COLAB"], "--config", CONFIG, operation],
                          env=env, text=True, capture_output=True, check=True, timeout=55)


def check_teardown(env):
    for iteration in range(5):
        local = cli(env, "status").stdout.strip()
        remote = cli(env, "sessions").stdout.strip()
        if local == LOCAL_EMPTY and remote == SERVER_EMPTY:
            for line in (local, remote):
                print(line, flush=True)
            return {"checked_utc": utc_now(), "local_status": local, "server_status": remote}
        if iteration < 4:
            time.sleep(2)
    raise RuntimeError("Colab still reports an active local session or server assignment")


def run(rl_only=False):
    work = ROOT / ".scratch" / ("colab-rl" if rl_only else "colab")
    work.mkdir(parents=True, exist_ok=True)
    manifest = stage(work, rl_only)
    env = colab_env(work)
    env["LADDER_RL_ONLY"] = "1" if rl_only else "0"
    report_names = ("rl_oracle.json",) if rl_only else ("cuda_l4_oracle.json", "rl_oracle.json")
    if cli(env, "status").stdout.strip() != LOCAL_EMPTY:
        raise RuntimeError("The isolated Colab config already contains a session")
    if cli(env, "sessions").stdout.strip() != SERVER_EMPTY:
        raise RuntimeError("A pre-existing Colab assignment prevents a clean zero-leak check")
    for filename in report_names:
        (work / filename).unlink(missing_ok=True)
    started = utc_now()
    process = None
    packets = {}
    try:
        with (work / "remote_stdout.log").open("w") as log:
            process = subprocess.Popen(["/bin/bash", str(ROOT / "run_colab_ladder.sh"), str(work)],
                                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace")
            for line in process.stdout:
                log.write(line)
                if line.startswith(RESULT_PREFIX):
                    _, filename, digest, encoded = line.split()
                    packets[filename] = (digest, encoded)
                else:
                    print(line, end="", flush=True)
            process.wait()
    finally:
        cleanup = check_teardown(env)
        write_json(RESULTS / "colab_teardown.json", cleanup)
    for filename in report_names:
        track = "A-" if filename.startswith("cuda") else "B-"
        expected = {(row["model"], row["case"]) for row in manifest
                    if row["case"].startswith(track) and row["status"] in {"returned", "no_implementation"}}
        if filename in packets:
            digest, encoded = packets[filename]
            raw = gzip.decompress(base64.b64decode(encoded, validate=True))
            if sha256(raw) != digest:
                raise RuntimeError(f"Colab result checksum mismatch: {filename}")
            report = json.loads(raw)
            scored = {(row["model"], row["case"]) for row in report["candidates"]}
            report["batch_complete"] = scored == expected
        else:
            report = {"status": "unmeasured", "hardware": None, "batch_complete": False,
                      "candidates": [], "reason": "Colab did not produce a report"}
        report["started_utc"] = started
        report["finished_utc"] = utc_now()
        report["teardown"] = cleanup
        write_json(RESULTS / filename, report)
    if process.returncode:
        raise SystemExit(process.returncode)
    for filename in report_names:
        if not json.loads((RESULTS / filename).read_text())["batch_complete"]:
            raise RuntimeError(f"Incomplete batch report: {filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-only", action="store_true")
    run(parser.parse_args().rl_only)
