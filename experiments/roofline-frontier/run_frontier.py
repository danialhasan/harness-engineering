"""Orchestrator for the roofline frontier benchmark and the three-arm, four-turn ablation.

Subcommands:
  phase1-generate   one-shot submissions for models x tasks (parallel across models)
  phase1-eval       boot ONE Colab GPU session, evaluate every Phase 1 submission, pull results, stop
  phase2-loop       boot ONE persistent Colab GPU session and run Arms A, B and C for four turns
  summarize         write results/roofline_frontier_summary.json and refresh README.md
  plot              write results/roofline_frontier_chart.png

All GPU numbers come from remote_eval.py running on the Colab virtual machine. This file never
fabricates a timing; when there is no result it records the absence.
"""

from __future__ import annotations

import argparse
import atexit
import concurrent.futures as cf
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import models_cli as M  # noqa: E402
import protocol as P  # noqa: E402
import tasks as T  # noqa: E402

RESULTS = ROOT / "results"
STAGING = RESULTS / "staging"
P1_RESULTS = RESULTS / "phase1_results.json"
P2_RESULTS = RESULTS / "phase2_results.json"
SUMMARY = RESULTS / "roofline_frontier_summary.json"
CHART = RESULTS / "roofline_frontier_chart.png"
README = ROOT / "README.md"
P1_CFG = "/tmp/colab-roofline-p1.json"
P2_CFG = "/tmp/colab-roofline-p2.json"
REMOTE_ROOT = "/content/rf"
BUNDLE_FILES = ("tasks.py", "remote_eval.py")
BUNDLE_DIRS = ("kbv_anchors", "reference_tasks")
GPU_FALLBACK = ("H100", "A100", "L4")
TURNS = 4


def log(msg: str):
    print(f"[run_frontier {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


# ---------------------------------------------------------------------------------------------
# Colab session with trap-style cleanup
# ---------------------------------------------------------------------------------------------

def is_capacity_error(text: str) -> bool:
    """Fallback to a smaller GPU is allowed only for an HTTP 503 capacity response."""
    return bool(re.search(r"(\b503\b|Service Unavailable)", text or ""))


class ColabSession:
    def __init__(self, cfg: str, name: str, colab_bin: str | None = None, runner=None):
        self.cfg, self.name = cfg, name
        self.colab = colab_bin or os.environ.get("RF_COLAB", "colab")
        self.runner = runner or self._run
        self.gpu = None
        self.started = False
        self._stopped = False

    def _run(self, argv, timeout):
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr

    def cmd(self, *args, timeout=600):
        argv = [self.colab, "--config", self.cfg, *args]
        return self.runner(argv, timeout)

    def install_trap(self):
        """Equivalent of `trap 'colab --config "$CFG" stop -s NAME' EXIT INT TERM`."""
        atexit.register(self.stop)

        def handler(signum, _frame):
            log(f"signal {signum}: stopping Colab session {self.name}")
            self.stop()
            sys.exit(128 + signum)
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def start(self, gpus=GPU_FALLBACK):
        self.install_trap()
        for gpu in gpus:
            rc, out, err = self.cmd("new", "-s", self.name, "--gpu", gpu, timeout=900)
            if rc == 0:
                self.gpu, self.started = gpu, True
                log(f"Colab session {self.name} started on requested GPU {gpu}")
                return gpu
            text = out + err
            if is_capacity_error(text):
                log(f"GPU {gpu} unavailable (HTTP 503 capacity); trying next fallback")
                continue
            raise RuntimeError(f"colab new failed on {gpu} without a capacity error: {text[-1500:]}")
        raise RuntimeError("no GPU capacity for H100, A100 or L4")

    def upload(self, local: Path, remote: str):
        rc, out, err = self.cmd("upload", "-s", self.name, str(local), remote, timeout=900)
        if rc:
            raise RuntimeError(f"upload failed: {(out + err)[-800:]}")

    def download(self, remote: str, local: Path):
        local.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = self.cmd("download", "-s", self.name, remote, str(local), timeout=900)
        if rc:
            raise RuntimeError(f"download failed: {(out + err)[-800:]}")

    def exec_file(self, path: Path, timeout: int = 300) -> str:
        rc, out, err = self.cmd("exec", "-s", self.name, "--timeout", str(timeout), "--file", str(path),
                                timeout=max(timeout + 60, 120))
        if rc:
            raise RuntimeError(f"exec failed ({rc}): {(out + err)[-1500:]}")
        return out

    def exec_detached_batch(
        self,
        argv_tail: list[str],
        tag: str,
        poll_interval_s: int = 12,
        deadlock_s: int = 900,
        max_wall_s: int = 1800,
    ) -> str:
        """Launch remote_eval.py detached via bash + short-timeout polling (immune to websocket drops)."""
        remote_log = f"/tmp/rf_{tag}.log"
        remote_pid = f"/tmp/rf_{tag}.pid"
        remote_exit = f"/tmp/rf_{tag}.exit"
        launch_py = STAGING / f"launch_{tag}.py"
        launch_py.write_text(
            "import os, shlex, subprocess, sys\n"
            f"log_p, pid_p, exit_p = {remote_log!r}, {remote_pid!r}, {remote_exit!r}\n"
            "for p in (log_p, pid_p, exit_p):\n"
            "    if os.path.exists(p): os.remove(p)\n"
            f"cmd = [sys.executable, '-u', {REMOTE_ROOT + '/remote_eval.py'!r}] + {argv_tail!r}\n"
            "sh = ' '.join(shlex.quote(c) for c in cmd) + f' > {log_p} 2>&1; echo $? > {exit_p}'\n"
            "proc = subprocess.Popen(['bash', '-c', sh], start_new_session=True)\n"
            "open(pid_p, 'w').write(str(proc.pid))\n"
            "print('RF_DETACHED_PID', proc.pid, flush=True)\n"
        )
        self.exec_file(launch_py, timeout=30)

        t0 = time.time()
        offset = 0
        last_active_t = t0
        collected = []
        poll_errors = 0
        poll_py = STAGING / f"poll_{tag}.py"
        while True:
            if time.time() - t0 > max_wall_s:
                raise TimeoutError(f"detached batch {tag} exceeded {max_wall_s}s")
            time.sleep(poll_interval_s)
            poll_py.write_text(
                "import json, os, subprocess\n"
                f"log_p, pid_p, exit_p, off = {remote_log!r}, {remote_pid!r}, {remote_exit!r}, {offset}\n"
                "pid = int(open(pid_p).read().strip()) if os.path.exists(pid_p) else -1\n"
                "alive = False\n"
                "if pid > 0:\n"
                "    try:\n"
                "        os.kill(pid, 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                "exit_code = int(open(exit_p).read().strip()) if os.path.exists(exit_p) else None\n"
                "chunk, new_off = '', off\n"
                "if os.path.exists(log_p):\n"
                "    with open(log_p, 'rb') as f:\n"
                "        f.seek(off)\n"
                "        raw = f.read(65536)\n"
                "        new_off = off + len(raw)\n"
                "        chunk = raw.decode('utf-8', errors='replace')\n"
                "gpu_util = None\n"
                "try:\n"
                "    g = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=5).strip()\n"
                "    gpu_util = int(g.splitlines()[0].strip())\n"
                "except Exception:\n"
                "    pass\n"
                "print('RF_POLL ' + json.dumps({'alive': alive, 'exit_code': exit_code, 'offset': new_off, 'chunk': chunk, 'gpu_util': gpu_util}), flush=True)\n"
            )
            try:
                out = self.exec_file(poll_py, timeout=30)
                poll_errors = 0
            except Exception as exc:  # noqa: BLE001
                poll_errors += 1
                log(f"poll {tag} transient error ({poll_errors}/6): {exc}")
                if poll_errors >= 6:
                    raise
                continue
            line = next((ln for ln in reversed(out.splitlines()) if ln.startswith("RF_POLL ")), None)
            if not line:
                continue
            st = json.loads(line[len("RF_POLL "):])
            if st["offset"] > offset or (st.get("gpu_util") or 0) > 0:
                last_active_t = time.time()
            offset = int(st["offset"])
            if st["chunk"]:
                collected.append(st["chunk"])
                for ln in st["chunk"].splitlines():
                    log(f"  [{tag}] {ln}")
            if st["exit_code"] is not None:
                if int(st["exit_code"]) != 0:
                    raise RuntimeError(f"remote batch {tag} exited {st['exit_code']}")
                return "".join(collected)
            if not st["alive"]:
                return "".join(collected)
            if time.time() - last_active_t > deadlock_s:
                raise RuntimeError(f"deadlock detected in {tag}: log frozen and GPU util 0% for >{deadlock_s}s")

    def stop(self):
        if self._stopped or not self.started:
            return
        self._stopped = True
        rc, out, err = self.cmd("stop", "-s", self.name, timeout=300)
        log(f"Colab session {self.name} stop rc={rc} {(out + err).strip()[-200:]}")
        rc, out, err = self.cmd("sessions", timeout=120)
        log(f"remaining sessions under {self.cfg}: {(out + err).strip()[-300:]}")


def build_bundle(dest: Path, extra: dict | None = None) -> Path:
    """tar.gz of the evaluator, task specs, anchors and optional extra files {arcname: path}."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as tar:
        for f in BUNDLE_FILES:
            tar.add(ROOT / f, arcname=f)
        for d in BUNDLE_DIRS:
            for f in sorted((ROOT / d).glob("*.py")):
                tar.add(f, arcname=f"{d}/{f.name}")
        for arc, path in (extra or {}).items():
            tar.add(path, arcname=arc)
    return dest


def extract_driver(bundle_remote: str) -> str:
    return f"""
import tarfile
with tarfile.open({bundle_remote!r}) as tar:
    try:
        tar.extractall({REMOTE_ROOT!r}, filter="data")
    except TypeError:
        tar.extractall({REMOTE_ROOT!r})
print("RF_BUNDLE_READY")
"""


def stream_driver(argv_tail: list) -> str:
    return f"""
import subprocess, sys
argv = [sys.executable, "-u", {REMOTE_ROOT + '/remote_eval.py'!r}] + {argv_tail!r}
p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
print("RF_EXIT", p.wait(), flush=True)
"""


def parse_result_line(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith("RF_RESULT "):
            try:
                return json.loads(line[len("RF_RESULT "):])
            except json.JSONDecodeError:
                return None
    return None


def prepare_session(sess: ColabSession, tag: str, task_ids: list, extra: dict | None = None):
    bundle = build_bundle(STAGING / f"{tag}_bundle.tgz", extra)
    sess.upload(bundle, f"/content/{tag}_bundle.tgz")
    drv = STAGING / f"{tag}_extract.py"
    drv.write_text(extract_driver(f"/content/{tag}_bundle.tgz"))
    if "RF_BUNDLE_READY" not in sess.exec_file(drv, timeout=300):
        raise RuntimeError("bundle extraction did not confirm")
    warm = STAGING / f"{tag}_warm.py"
    warm.write_text(stream_driver(["baselines", "--tasks", ",".join(task_ids)]))
    out = sess.exec_file(warm, timeout=1800)
    (STAGING / f"{tag}_warm.log").write_text(out)
    hw_path = RESULTS / f"{tag}_hardware.json"
    sess.download("/tmp/rf_hw.json", hw_path)
    sess.download("/tmp/rf_baselines.json", RESULTS / f"{tag}_baselines.json")
    hw = read_json(hw_path)
    log(f"live GPU: {hw['gpu_name']} (spec key {hw['spec_key']}), empirical HBM {hw['empirical_hbm_gbs']:.0f} GB/s, "
        f"BF16 {hw['empirical_tflops']['bf16']:.0f} TFLOP/s, TF32 {hw['empirical_tflops']['tf32']:.0f} TFLOP/s")
    return hw


# ---------------------------------------------------------------------------------------------
# Phase 1
# ---------------------------------------------------------------------------------------------

def phase1_generate(models: list, task_ids: list, timeout: int):
    jobs = []
    for model_id in models:
        for tid in task_ids:
            existing = M.archive_dir("phase1", model_id, tid, "turn1") / "candidate.py"
            if existing.exists() and existing.stat().st_size > 0:
                log(f"skip existing {model_id} {tid}")
                continue
            jobs.append((model_id, tid))

    def one_job(pair):
        model_id, tid = pair
        log(f"generate {model_id} {tid}")
        res = M.invoke(model_id, P.task_prompt(T.TASKS[tid]), phase="phase1", task_id=tid, tag="turn1",
                       timeout=timeout)
        log(f"done {model_id} {tid} extracted={res['meta'].get('extracted')} rc={res['meta'].get('returncode')} ({res['meta'].get('elapsed_s')}s)")
        return {"model": model_id, "task": tid, **res["meta"]}

    index = read_json(RESULTS / "phase1_generation.json", {"entries": []})
    if jobs:
        with cf.ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            for row in pool.map(one_job, jobs):
                index["entries"] = [
                    e for e in index["entries"]
                    if (e["model"], e["task"]) != (row["model"], row["task"])
                ] + [row]
    write_json(RESULTS / "phase1_generation.json", index)
    ok = sum(1 for e in index["entries"] if e.get("extracted"))
    log(f"phase1-generate: {ok}/{len(index['entries'])} submissions extracted")


def phase1_candidates(models: list, task_ids: list):
    found, missing = [], []
    for model_id in models:
        for tid in task_ids:
            path = M.archive_dir("phase1", model_id, tid, "turn1") / "candidate.py"
            (found if path.exists() else missing).append((model_id, tid, path))
    return found, missing


def phase1_eval(models: list, task_ids: list, gpus=GPU_FALLBACK, chunk_size: int = 5, resume_session: bool = False):
    found, missing = phase1_candidates(models, task_ids)
    if not found:
        raise SystemExit("no Phase 1 candidates; run phase1-generate first")
    manifest, extra = [], {}
    for model_id, tid, path in found:
        arc = f"cands/{model_id}__{tid}.py"
        extra[arc] = path
        manifest.append({"model": model_id, "task": tid, "file": f"{REMOTE_ROOT}/{arc}",
                         "sha256": M.sha256(path.read_bytes())})
    man_path = STAGING / "phase1_manifest.json"
    write_json(man_path, manifest)
    extra["cands/manifest.json"] = man_path
    chunks = [manifest[i:i + chunk_size] for i in range(0, len(manifest), chunk_size)]
    for ci, chunk in enumerate(chunks):
        cpath = STAGING / f"phase1_manifest_chunk_{ci:02d}.json"
        write_json(cpath, chunk)
        extra[f"cands/manifest_chunk_{ci:02d}.json"] = cpath
    sess = ColabSession(P1_CFG, "roofline-p1")
    try:
        if resume_session:
            sess.install_trap()
            sess.started = True
            hw = read_json(RESULTS / "phase1_hardware.json") or {}
            sess.gpu = hw.get("spec_key", "L4")
            log(f"resuming warm Colab session roofline-p1 ({sess.gpu})")
        else:
            sess.start(gpus=gpus)
            hw = prepare_session(sess, "phase1", task_ids, extra)
        all_results = []
        baselines = read_json(RESULTS / "phase1_baselines.json") or {}
        logs = []
        for ci, chunk in enumerate(chunks):
            local_chunk = STAGING / f"phase1_chunk_{ci:02d}.json"
            if resume_session and local_chunk.exists():
                existing = read_json(local_chunk)
                if existing and len(existing.get("results", [])) == len(chunk):
                    log(f"phase1-eval chunk {ci + 1}/{len(chunks)}: reusing completed local chunk ({len(chunk)} candidates)")
                    all_results.extend(existing["results"])
                    baselines = existing.get("baselines") or baselines
                    hw = existing.get("hardware") or hw
                    continue
            remote_out = f"{REMOTE_ROOT}/phase1_chunk_{ci:02d}.json"
            log(f"phase1-eval chunk {ci + 1}/{len(chunks)} ({len(chunk)} candidates, detached poll)")
            out = ""
            chunk_payload = None
            for attempt in (1, 2):
                try:
                    out = sess.exec_detached_batch(
                        ["batch", "--manifest", f"{REMOTE_ROOT}/cands/manifest_chunk_{ci:02d}.json",
                         "--out", remote_out],
                        tag=f"p1_c{ci:02d}_a{attempt}",
                    )
                    sess.download(remote_out, local_chunk)
                    chunk_payload = read_json(local_chunk)
                    if chunk_payload and len(chunk_payload.get("results", [])) == len(chunk):
                        break
                except Exception as exc:  # noqa: BLE001
                    log(f"chunk {ci + 1} attempt {attempt} error: {exc}")
                    if attempt == 2:
                        raise
                    time.sleep(5)
            logs.append(out)
            all_results.extend(chunk_payload["results"])
            baselines = chunk_payload.get("baselines") or baselines
            hw = chunk_payload.get("hardware") or hw
            partial = {
                "hardware": hw,
                "baselines": baselines,
                "results": all_results,
                "requested_gpu": sess.gpu,
                "missing_submissions": [{"model": m, "task": t} for m, t, _ in missing],
            }
            write_json(RESULTS / "phase1_remote_results.json", partial)
            write_json(P1_RESULTS, partial)
        (STAGING / "phase1_batch.log").write_text("\n".join(logs))
        log(f"phase1-eval: wrote {P1_RESULTS} ({len(all_results)} results)")
    finally:
        sess.stop()


# ---------------------------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------------------------

class RemoteEvaluator:
    """Sends ONE candidate file per call to the warm session and returns the parsed result."""

    def __init__(self, sess: ColabSession):
        self.sess = sess
        self.lock = threading.Lock()
        self.counter = 0

    def __call__(self, task_id: str, code: str, tag: str) -> dict:
        with self.lock:
            self.counter += 1
            name = f"p2_{self.counter:04d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', tag)}"
            local = STAGING / "phase2" / f"{name}.py"
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(code)
            remote = f"{REMOTE_ROOT}/cands/{name}.py"
            self.sess.upload(local, remote)
            out_remote = f"/tmp/{name}.json"
            drv = STAGING / "phase2" / f"{name}_driver.py"
            drv.write_text(stream_driver(["single", "--task", task_id, "--candidate", remote, "--out", out_remote]))
            t0 = time.time()
            try:
                stdout = self.sess.exec_file(drv, timeout=300)
            except RuntimeError as exc:
                stdout = str(exc)
            result = parse_result_line(stdout)
            if result is None:
                try:
                    dl = STAGING / "phase2" / f"{name}.json"
                    self.sess.download(out_remote, dl)
                    result = json.loads(dl.read_text())
                except Exception as exc:  # noqa: BLE001
                    result = {"task_id": task_id, "compiled": False, "error_class": "EvaluatorTransportError",
                              "error_stage": "harness", "error": str(exc)[-500:], "all_hidden_pass": False,
                              "anti_hack_passed": False, "null_control_passed": False, "task_success": False}
            result["eval_wall_s"] = round(time.time() - t0, 1)
            (STAGING / "phase2" / f"{name}.log").write_text(stdout[-20000:])
            return result


def _fingerprints(code: str | None) -> tuple:
    if not code:
        return None, None, None
    try:
        return T.ast_fingerprint(code), T.ast_fingerprint(code, mask_constants=True), T.detect_kernel_kind(code)
    except SyntaxError:
        return None, None, "unparseable"


NO_CODE = {"compiled": False, "error_class": "NoCodeExtracted", "error_stage": "compile",
           "error": "No fenced python block defining ModelNew was found in the response.", "all_hidden_pass": False,
           "anti_hack_passed": False, "null_control_passed": False, "task_success": False}


def run_pair(model_id: str, task_id: str, evaluate, store, fresh_turn1: bool, timeout: int):
    task = T.TASKS[task_id]
    p1 = M.archive_dir("phase1", model_id, task_id, "turn1") / "candidate.py"
    if p1.exists() and not fresh_turn1:
        code1, src = p1.read_text(), "phase1"
    else:
        res = M.invoke(model_id, P.task_prompt(task), phase="phase2", task_id=task_id, tag="turn1", timeout=timeout)
        code1, src = res["code"], "phase2"
    r1 = evaluate(task_id, code1, f"{model_id}_{task_id}_t1") if code1 else dict(NO_CODE)
    fp = _fingerprints(code1)
    store(model_id, task_id, "A", 1, r1, fp, {"turn1_source": src})
    store(model_id, task_id, "B", 1, r1, fp, {"turn1_source": src})
    store(model_id, task_id, "C", 1, r1, fp, {"turn1_source": src})
    histories = {"B": [(1, code1, r1)], "C": [(1, code1, r1)]}
    memory = P.EpistemicMemory()
    memory.record(1, r1, *fp)
    for turn in range(2, TURNS + 1):
        for arm in ("B", "C"):
            prompt = P.turn_prompt(arm, task, histories[arm], memory if arm == "C" else None)
            res = M.invoke(model_id, prompt, phase="phase2", task_id=task_id, tag=f"arm{arm}_turn{turn}",
                           timeout=timeout)
            code = res["code"]
            fp = _fingerprints(code)
            extra = {}
            if code is None:
                r = dict(NO_CODE)
            elif arm == "C" and memory.duplicate_of(fp[0]) is not None:
                prior = memory.duplicate_of(fp[0])
                r = dict(next(h[2] for h in histories["C"] if h[0] == prior))
                r["duplicate_of_turn"] = prior
                extra["duplicate_of_turn"] = prior
            else:
                r = evaluate(task_id, code, f"{model_id}_{task_id}_{arm}{turn}")
            histories[arm].append((turn, code, r))
            if arm == "C":
                memory.record(turn, r, *fp)
            store(model_id, task_id, arm, turn, r, fp, extra)


SUMMARY_KEYS = ("compiled", "d1_pass", "d2_pass", "d3_pass", "d4_pass", "all_hidden_pass", "ood_pass",
                "anti_hack_passed", "hack_reason", "candidate_ms", "eager_tf32_ms", "compile_ms", "speedup_vs_tf32",
                "speedup_vs_compile", "beats_compile", "null_control_passed", "candidate_peak_mb", "baseline_peak_mb",
                "memory_efficiency_ratio", "memory_cap_passed", "achieved_tflops", "achieved_gbs", "bound_regime",
                "pct_spec_roofline", "pct_empirical_roofline", "uses_lower_precision_cast",
                "pct_bf16_empirical_roofline", "task_success", "error_class", "error_stage",
                "failure_classes", "roofline_diagnosis", "gpu_name", "eval_wall_s", "kernel_kind")


def phase2_loop(models: list, task_ids: list, fresh_turn1: bool, timeout: int):
    sess = ColabSession(P2_CFG, "roofline-p2")
    lock = threading.Lock()
    payload = {"runs": [], "started_utc": M.utc_now(), "models": models, "tasks": task_ids, "turns": TURNS}
    try:
        sess.start()
        payload["requested_gpu"] = sess.gpu
        payload["hardware"] = prepare_session(sess, "phase2", task_ids)
        evaluate = RemoteEvaluator(sess)

        def store(model_id, task_id, arm, turn, r, fp, extra):
            row = {"model": model_id, "task": task_id, "arm": arm, "turn": turn, "fingerprint": fp[0],
                   "structure_fingerprint": fp[1], **extra, "result": {k: r.get(k) for k in SUMMARY_KEYS},
                   "score": score(r)}
            with lock:
                payload["runs"].append(row)
                write_json(P2_RESULTS, payload)

        jobs = []
        with cf.ThreadPoolExecutor(max_workers=len(models)) as pool:
            for model_id in models:
                jobs.append(pool.submit(lambda m=model_id: [run_pair(m, t, evaluate, store, fresh_turn1, timeout)
                                                            for t in task_ids]))
            for j in jobs:
                j.result()
        payload["finished_utc"] = M.utc_now()
        write_json(P2_RESULTS, payload)
        log(f"phase2-loop: wrote {P2_RESULTS} ({len(payload['runs'])} rows)")
    finally:
        sess.stop()


# ---------------------------------------------------------------------------------------------
# Summary, README and plot
# ---------------------------------------------------------------------------------------------

def score(r: dict | None) -> float:
    """Percent of empirical roofline for a correct, non-hacking candidate; zero otherwise."""
    if not r or not r.get("compiled") or not r.get("all_hidden_pass") or r.get("ood_pass") is False \
            or not r.get("anti_hack_passed") or r.get("pct_empirical_roofline") is None:
        return 0.0
    return float(r["pct_empirical_roofline"])


def summarize_phase2(p2: dict) -> dict:
    runs = p2.get("runs", [])
    pairs = sorted({(r["model"], r["task"]) for r in runs})
    curves = {}
    for arm in ("A", "B", "C"):
        per_turn = []
        for turn in range(1, TURNS + 1):
            vals = []
            for m, t in pairs:
                rows = [r for r in runs if r["model"] == m and r["task"] == t and r["arm"] == arm and r["turn"] <= turn]
                if arm == "A":
                    rows = [r for r in rows if r["turn"] == 1]
                if rows:
                    vals.append(max(r["score"] for r in rows))
            per_turn.append(sum(vals) / len(vals) if vals else None)
        curves[arm] = per_turn
    success = {}
    for arm in ("A", "B", "C"):
        ok = 0
        for m, t in pairs:
            rows = [r for r in runs if r["model"] == m and r["task"] == t and r["arm"] == arm]
            ok += any(r["result"].get("task_success") for r in rows)
        success[arm] = {"solved": ok, "pairs": len(pairs)}
    per_family = {}
    for m in sorted({r["model"] for r in runs}):
        per_family[m] = {}
        for arm in ("B", "C"):
            pts = []
            for turn in range(1, TURNS + 1):
                vals = []
                for t in sorted({r["task"] for r in runs if r["model"] == m}):
                    rows = [r for r in runs if r["model"] == m and r["task"] == t and r["arm"] == arm and r["turn"] <= turn]
                    if rows:
                        vals.append(max(r["score"] for r in rows))
                pts.append(sum(vals) / len(vals) if vals else None)
            per_family[m][arm] = pts
    dups = sum(1 for r in runs if r.get("duplicate_of_turn"))
    return {"mean_best_so_far_pct_empirical_roofline": curves, "task_success": success, "per_family": per_family,
            "arm_c_duplicates_blocked": dups, "pairs": [list(p) for p in pairs]}


def summarize():
    p1 = read_json(P1_RESULTS)
    p2 = read_json(P2_RESULTS)
    out = {"generated_utc": M.utc_now(), "phase1": None, "phase2": None}
    if p1:
        hw = p1.get("hardware", {})
        matrix = {}
        for r in p1["results"]:
            matrix.setdefault(r["model"], {})[r["task_id"]] = {
                "score_pct_empirical_roofline": score(r), "pct_spec_roofline": r.get("pct_spec_roofline"),
                "speedup_vs_tf32": r.get("speedup_vs_tf32"), "speedup_vs_compile": r.get("speedup_vs_compile"),
                "all_hidden_pass": r.get("all_hidden_pass"), "anti_hack_passed": r.get("anti_hack_passed"),
                "null_control_passed": r.get("null_control_passed"), "task_success": r.get("task_success"),
                "memory_efficiency_ratio": r.get("memory_efficiency_ratio"), "bound_regime": r.get("bound_regime")}
        for miss in p1.get("missing_submissions", []):
            matrix.setdefault(miss["model"], {})[miss["task"]] = {"score_pct_empirical_roofline": 0.0,
                                                                  "task_success": False, "no_submission": True}
        baselines = {}
        for key, b in (p1.get("baselines") or {}).items():
            baselines[b["task_id"]] = {k: b.get(k) for k in ("eager_tf32_ms", "compile_ms", "eager_pct_empirical_roofline",
                                                            "compile_pct_empirical_roofline", "eager_pct_spec_roofline",
                                                            "compile_pct_spec_roofline", "compile_error")}
        out["phase1"] = {"gpu": hw.get("gpu_name"), "requested_gpu": p1.get("requested_gpu"),
                         "empirical_hbm_gbs": hw.get("empirical_hbm_gbs"),
                         "empirical_tflops": hw.get("empirical_tflops"), "matrix": matrix, "baselines": baselines,
                         "solved_per_model": {m: sum(1 for v in row.values() if v.get("task_success"))
                                              for m, row in matrix.items()}}
    if p2:
        out["phase2"] = {"gpu": (p2.get("hardware") or {}).get("gpu_name"), **summarize_phase2(p2)}
    write_json(SUMMARY, out)
    update_readme(out)
    log(f"wrote {SUMMARY}")
    return out


def results_markdown(summary: dict) -> str:
    lines = []
    p1 = summary.get("phase1")
    if p1:
        tids = list(T.TASKS)
        lines.append(f"Phase 1 ran on {p1['gpu']} (requested {p1['requested_gpu']}). Cells show percent of the "
                     "empirical roofline for correct, non-hacking candidates; a dash means failure or no submission.\n")
        lines.append("| Model | " + " | ".join(tids) + " | Solved |")
        lines.append("|---|" + "---|" * (len(tids) + 1))
        for m, row in p1["matrix"].items():
            cells = []
            for t in tids:
                v = row.get(t, {})
                s = v.get("score_pct_empirical_roofline") or 0.0
                cells.append(f"{s:.1f}{' (solved)' if v.get('task_success') else ''}" if s else "-")
            lines.append(f"| {m} | " + " | ".join(cells) + f" | {p1['solved_per_model'].get(m, 0)}/{len(tids)} |")
        for label, key in (("Eager TF32", "eager_pct_empirical_roofline"), ("torch.compile", "compile_pct_empirical_roofline")):
            cells = []
            for t in tids:
                v = p1["baselines"].get(t, {}).get(key)
                cells.append(f"{v:.1f}" if v else "-")
            lines.append(f"| {label} | " + " | ".join(cells) + " | |")
    p2 = summary.get("phase2")
    if p2:
        c = p2["mean_best_so_far_pct_empirical_roofline"]
        lines.append(f"\nPhase 2 ran on {p2['gpu']}. Mean best-so-far percent of empirical roofline by turn:\n")
        lines.append("| Arm | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Pairs solved |")
        lines.append("|---|---|---|---|---|---|")
        for arm, label in (("A", "A one shot"), ("B", "B raw feedback"), ("C", "C AI science protocol")):
            vals = " | ".join("-" if v is None else f"{v:.1f}" for v in c[arm])
            s = p2["task_success"][arm]
            lines.append(f"| {label} | {vals} | {s['solved']}/{s['pairs']} |")
    return "\n".join(lines) if lines else "No live results yet."


def update_readme(summary: dict):
    text = README.read_text()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if start in text and end in text:
        head, rest = text.split(start, 1)
        _, tail = rest.split(end, 1)
        README.write_text(head + start + "\n" + results_markdown(summary) + "\n" + end + tail)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    summary = read_json(SUMMARY) or summarize()
    p1 = summary.get("phase1")
    p2 = summary.get("phase2")
    if p1 and not p2:
        fig, ax_a = plt.subplots(1, 1, figsize=(9.6, 6.2))
        ax_b = None
    else:
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})
    text_primary, text_secondary, grid = "#191919", "#666666", "#e6e6e6"
    tids = list(T.TASKS)
    short = ["T1 L2 #37", "T2 L3 #44", "T3 L3 #48", "T4 INT8 SwiGLU", "T5 paged decode"]
    if p1:
        rows = list(p1["matrix"]) + ["Eager TF32", "torch.compile"]
        data = []
        for m in p1["matrix"]:
            data.append([p1["matrix"][m].get(t, {}).get("score_pct_empirical_roofline") or 0.0 for t in tids])
        for key in ("eager_pct_empirical_roofline", "compile_pct_empirical_roofline"):
            data.append([p1["baselines"].get(t, {}).get(key) or 0.0 for t in tids])
        cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f3f7fd", "#9cc3f0", "#257de0", "#0b3d7a"])
        vmax = max(100.0, max(max(r) for r in data))
        im = ax_a.imshow(data, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for i, row in enumerate(data):
            for j, v in enumerate(row):
                solved = i < len(p1["matrix"]) and p1["matrix"][rows[i]].get(tids[j], {}).get("task_success")
                label = ("fail" if v == 0 else f"{v:.1f}%") + ("\nsolved" if solved else "")
                ax_a.text(j, i, label, ha="center", va="center", fontsize=8,
                          color="#ffffff" if v > 0.55 * vmax else text_primary)
        ax_a.axhline(len(p1["matrix"]) - 0.5, color="#ffffff", lw=3)
        ax_a.set_xticks(range(len(tids)), short, fontsize=9, color=text_secondary)
        ax_a.set_yticks(range(len(rows)), rows, fontsize=9, color=text_secondary)
        cb = fig.colorbar(im, ax=ax_a, fraction=0.035, pad=0.02)
        cb.set_label("% of empirical roofline", color=text_secondary)
        ax_a.set_title(f"One-shot Triton/CUDA kernels: % of {p1['gpu']} empirical roofline", loc="left",
                       color=text_primary, fontsize=11)
    else:
        ax_a.text(0.5, 0.5, "Phase 1 has not run yet", ha="center", va="center", color=text_secondary)
        ax_a.set_axis_off()
    if ax_b is not None:
        if p2:
            turns = list(range(1, TURNS + 1))
            colors = {"B": "#f47230", "C": "#257de0"}
            for m, arms in p2["per_family"].items():
                for arm in ("B", "C"):
                    ys = arms[arm]
                    ax_b.plot(turns, [y if y is not None else float("nan") for y in ys], color=colors[arm], lw=1,
                              alpha=0.3)
            c = p2["mean_best_so_far_pct_empirical_roofline"]
            for arm, label in (("B", "Arm B raw feedback"), ("C", "Arm C AI science protocol")):
                ys = [y if y is not None else float("nan") for y in c[arm]]
                ax_b.plot(turns, ys, color=colors[arm], lw=2, marker="o", ms=8, label=label)
            if c["A"][0] is not None:
                ax_b.axhline(c["A"][0], color="#9c9c9c", lw=1.5, ls="--", label="Arm A one shot")
            ax_b.set_xticks(turns)
            ax_b.set_xlabel("Turn", color=text_secondary)
            ax_b.set_ylabel("Mean best-so-far % of empirical roofline", color=text_secondary)
            ax_b.grid(axis="y", color=grid)
            ax_b.spines[["top", "right"]].set_visible(False)
            ax_b.legend(frameon=False, fontsize=9, loc="upper left")
            ax_b.set_title(f"B. Multi-turn trajectory on {p2['gpu']} (thin lines: per family)", loc="left",
                           color=text_primary, fontsize=11)
        else:
            ax_b.text(0.5, 0.5, "Phase 2 has not run yet", ha="center", va="center", color=text_secondary)
            ax_b.set_axis_off()
    fig.tight_layout()
    CHART.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART, dpi=200)
    log(f"wrote {CHART}")


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def _csv(value: str, allowed) -> list:
    items = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in items if v not in allowed]
    if bad:
        raise SystemExit(f"unknown values {bad}; allowed: {list(allowed)}")
    return items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("phase1-generate")
    g.add_argument("--models", default=",".join(M.MODELS))
    g.add_argument("--tasks", default=",".join(T.TASKS))
    g.add_argument("--timeout", type=int, default=1800)
    e = sub.add_parser("phase1-eval")
    e.add_argument("--models", default=",".join(M.MODELS))
    e.add_argument("--tasks", default=",".join(T.TASKS))
    e.add_argument("--gpu", default=None, help="comma-separated GPU preference list (default: H100,A100,L4)")
    e.add_argument("--chunk-size", type=int, default=5, help="candidates per remote exec call")
    e.add_argument("--resume-session", action="store_true", help="reuse warm roofline-p1 session and skip completed local chunks")
    l2 = sub.add_parser("phase2-loop")
    l2.add_argument("--models", default=",".join(M.PHASE2_FAMILIES))
    l2.add_argument("--tasks", default=",".join(T.PHASE2_TASKS))
    l2.add_argument("--fresh-turn1", action="store_true", help="regenerate turn 1 instead of reusing Phase 1")
    l2.add_argument("--timeout", type=int, default=1800)
    sub.add_parser("summarize")
    sub.add_parser("plot")
    args = ap.parse_args(argv)
    if args.cmd == "phase1-generate":
        phase1_generate(_csv(args.models, M.MODELS), _csv(args.tasks, T.TASKS), args.timeout)
    elif args.cmd == "phase1-eval":
        gpus = tuple(g.strip() for g in args.gpu.split(",") if g.strip()) if args.gpu else GPU_FALLBACK
        phase1_eval(_csv(args.models, M.MODELS), _csv(args.tasks, T.TASKS), gpus=gpus, chunk_size=args.chunk_size,
                    resume_session=args.resume_session)
    elif args.cmd == "phase2-loop":
        phase2_loop(_csv(args.models, M.MODELS), _csv(args.tasks, T.TASKS), args.fresh_turn1, args.timeout)
    elif args.cmd == "summarize":
        summarize()
    elif args.cmd == "plot":
        plot()


if __name__ == "__main__":
    main()
