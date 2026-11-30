#!/usr/bin/env bash
set -euo pipefail
# Detached launch + short-timeout polling (immune to Jupyter websocket drops).
# The parent checks both locally tracked state and server-side assignments after EXIT.
trap "$LADDER_COLAB --config /tmp/colab-ladder.json stop -s ladder-l4 || true" EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

WORK="$1"
export COLAB_CLI_ASSIGN_RETRIES="${COLAB_CLI_ASSIGN_RETRIES:-2}"
export COLAB_CLI_RETRY_BACKOFF="${COLAB_CLI_RETRY_BACKOFF:-5}"

if [[ "${LADDER_RL_ONLY:-0}" == "1" ]]; then
    "$LADDER_COLAB" --config /tmp/colab-ladder.json new -s ladder-l4
else
    "$LADDER_COLAB" --config /tmp/colab-ladder.json new -s ladder-l4 --gpu L4
fi

"$LADDER_COLAB" --config /tmp/colab-ladder.json upload -s ladder-l4 "$WORK/remote_job.py" /content/ladder_remote_job.py

cat << 'PYLAUNCH' > "$WORK/launch_detached.py"
import os, subprocess, sys
for p in ("/tmp/ladder.log", "/tmp/ladder.pid", "/tmp/ladder.exit"):
    if os.path.exists(p):
        os.remove(p)
cmd = f"{sys.executable} -u /content/ladder_remote_job.py > /tmp/ladder.log 2>&1; echo $? > /tmp/ladder.exit"
proc = subprocess.Popen(["bash", "-c", cmd], start_new_session=True)
open("/tmp/ladder.pid", "w").write(str(proc.pid))
print(f"[ladder-detached] launched pid={proc.pid}", flush=True)
PYLAUNCH

"$LADDER_COLAB" --config /tmp/colab-ladder.json exec -s ladder-l4 --timeout 30 --file "$WORK/launch_detached.py"

/opt/homebrew/bin/python3.11 - "$WORK" << 'PYPOLL'
import json, os, subprocess, sys, time
from pathlib import Path

work = Path(sys.argv[1])
colab = os.environ["LADDER_COLAB"]
offset = 0
last_active = time.time()
poll_errors = 0
poll_py = work / "poll_detached.py"

while True:
    time.sleep(10)
    poll_py.write_text(
        "import json, os, subprocess\n"
        f"off = {offset}\n"
        "pid = int(open('/tmp/ladder.pid').read().strip()) if os.path.exists('/tmp/ladder.pid') else -1\n"
        "alive = False\n"
        "if pid > 0:\n"
        "    try:\n"
        "        os.kill(pid, 0)\n"
        "        alive = True\n"
        "    except OSError:\n"
        "        alive = False\n"
        "exit_code = int(open('/tmp/ladder.exit').read().strip()) if os.path.exists('/tmp/ladder.exit') else None\n"
        "chunk, new_off = '', off\n"
        "if os.path.exists('/tmp/ladder.log'):\n"
        "    with open('/tmp/ladder.log', 'rb') as f:\n"
        "        f.seek(off)\n"
        "        raw = f.read(131072)\n"
        "        new_off = off + len(raw)\n"
        "        chunk = raw.decode('utf-8', errors='replace')\n"
        "gpu_util = None\n"
        "try:\n"
        "    g = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], text=True, timeout=5).strip()\n"
        "    gpu_util = int(g.splitlines()[0].strip())\n"
        "except Exception:\n"
        "    pass\n"
        "print('LADDER_POLL ' + json.dumps({'alive': alive, 'exit_code': exit_code, 'offset': new_off, 'chunk': chunk, 'gpu_util': gpu_util}), flush=True)\n"
    )
    try:
        proc = subprocess.run(
            [colab, "--config", "/tmp/colab-ladder.json", "exec", "-s", "ladder-l4", "--timeout", "30", "--file", str(poll_py)],
            capture_output=True, text=True, timeout=65,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stdout + proc.stderr)[-400:])
        poll_errors = 0
    except Exception as exc:
        poll_errors += 1
        print(f"[ladder-detached] transient poll error {poll_errors}/6: {exc}", flush=True)
        if poll_errors >= 6:
            sys.exit(1)
        continue

    line = next((ln for ln in reversed(proc.stdout.splitlines()) if ln.startswith("LADDER_POLL ")), None)
    if not line:
        continue
    st = json.loads(line[len("LADDER_POLL "):])
    if st["offset"] > offset or (st.get("gpu_util") or 0) > 0:
        last_active = time.time()
    offset = int(st["offset"])
    if st["chunk"]:
        sys.stdout.write(st["chunk"])
        sys.stdout.flush()
    if st["exit_code"] is not None:
        # Drain any trailing bytes of /tmp/ladder.log (e.g., compressed LADDER_RESULT payload)
        while True:
            poll_py.write_text(
                "import json, os\n"
                f"off = {offset}\n"
                "chunk, new_off = '', off\n"
                "if os.path.exists('/tmp/ladder.log'):\n"
                "    with open('/tmp/ladder.log', 'rb') as f:\n"
                "        f.seek(off)\n"
                "        raw = f.read(524288)\n"
                "        new_off = off + len(raw)\n"
                "        chunk = raw.decode('utf-8', errors='replace')\n"
                "print('LADDER_DRAIN ' + json.dumps({'offset': new_off, 'chunk': chunk}), flush=True)\n"
            )
            dp = subprocess.run(
                [colab, "--config", "/tmp/colab-ladder.json", "exec", "-s", "ladder-l4", "--timeout", "30", "--file", str(poll_py)],
                capture_output=True, text=True, timeout=65, check=True,
            )
            dl = next(ln for ln in reversed(dp.stdout.splitlines()) if ln.startswith("LADDER_DRAIN "))
            ds = json.loads(dl[len("LADDER_DRAIN "):])
            if ds["offset"] == offset:
                break
            offset = int(ds["offset"])
            sys.stdout.write(ds["chunk"])
            sys.stdout.flush()
        sys.exit(int(st["exit_code"]))
    if not st["alive"]:
        sys.exit(1)
    if time.time() - last_active > 900 and st.get("gpu_util") == 0:
        print("[ladder-detached] DEADLOCK detected (frozen log + 0% GPU for >900s)", flush=True)
        sys.exit(124)
PYPOLL
