#!/usr/bin/env python3
"""RunPod pod control from the dev machine: status, list, start, stop, restart.

The working REST base is ``https://api.runpod.io/v2`` with a bearer key (the same
endpoint the ``runpod`` SDK uses); ``rest.runpod.io`` does not resolve here. The
key is read from ``$RUNPOD_API_KEY`` or ``~/.runpod_api_key`` (mode 600) and is
never echoed. Nothing is stopped/restarted without the explicit subcommand.

    scripts/ops/pod_ctl.py status      # our pod: state, cost, uptime, SSH endpoint
    scripts/ops/pod_ctl.py list        # all pods on the account
    scripts/ops/pod_ctl.py start       # start a stopped pod, wait until RUNNING
    scripts/ops/pod_ctl.py restart     # restart (kills running jobs; volume persists)
    scripts/ops/pod_ctl.py stop        # stop (billing stops; volume persists)
    scripts/ops/pod_ctl.py endpoint    # print "<host> <port>" for SSH
    scripts/ops/pod_ctl.py gpus        # available GPU types and prices

Env: ``RUNPOD_API_KEY`` (or ``~/.runpod_api_key``), ``POD_ID`` (default: our A40).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
DEFAULT_POD_ID = "miu56crwst55ag"


def _api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        path = Path.home() / ".runpod_api_key"
        if path.is_file():
            key = path.read_text().strip()
    if not key:
        raise SystemExit("error: set RUNPOD_API_KEY or create ~/.runpod_api_key (chmod 600)")
    return key


def _request(method: str, path: str, body: dict | None = None) -> dict:
    key = _api_key()
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        API + path,
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=40) as response:
            raw = response.read().decode()
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="ignore")[:400]
        raise SystemExit(f"error: {method} {path} -> HTTP {error.code}: {detail}") from error
    return json.loads(raw) if raw else {}


def _pod(pod_id: str) -> dict:
    data = _request("GET", f"/pods/{pod_id}")
    pod = data.get("pod", data)
    if not isinstance(pod, dict) or not pod.get("id"):
        raise SystemExit(f"error: pod {pod_id} not found")
    return pod


def _ssh_endpoint(pod: dict) -> str:
    ports = ((pod.get("runtime") or {}).get("ports")) or []
    ssh = next((port for port in ports if port.get("private") == 22), None)
    return f"{ssh['ip']}:{ssh['public']}" if ssh else "-"


def _format(pod: dict) -> str:
    runtime = pod.get("runtime") or {}
    gpu = pod.get("gpu") or ""
    uptime = runtime.get("uptime", 0) / 3600.0
    actions = ", ".join(pod.get("actions") or [])
    return (
        f"id:       {pod.get('id')}\n"
        f"name:     {pod.get('name')}\n"
        f"status:   {pod.get('status')}\n"
        f"hourly:   ${pod.get('cost')}/h\n"
        f"gpu:      {pod.get('gpuCount', 1)} x {gpu} ({pod.get('dataCenterId')})\n"
        f"uptime:   {uptime:.1f} h\n"
        f"ssh:      {_ssh_endpoint(pod)}\n"
        f"actions:  {actions}"
    )


def _wait_running(pod_id: str, timeout_s: int = 300) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status = _pod(pod_id).get("status")
        if status == "RUNNING":
            print("RUNNING")
            return
        time.sleep(5)
    raise SystemExit("error: pod did not reach RUNNING within 5 minutes")


def main(argv: list[str]) -> int:
    command = argv[1] if len(argv) > 1 else "status"
    pod_id = os.environ.get("POD_ID", DEFAULT_POD_ID)
    if command == "status":
        print(_format(_pod(pod_id)))
    elif command == "endpoint":
        pod = _pod(pod_id)
        ssh = _ssh_endpoint(pod)
        print(ssh.replace(":", " "))
    elif command == "list":
        data = _request("GET", "/pods")
        for pod in data.get("pods", []):
            print(f"{pod.get('id')}  {pod.get('status', ''):10s} ${pod.get('cost')}/h  {pod.get('name')}")
    elif command in ("start", "restart", "stop"):
        if command == "stop":
            print(f"stopping {pod_id} (billing stops, volume persists) ...")
        elif command == "restart":
            print(f"restarting {pod_id} (running jobs are killed; volume persists) ...")
        else:
            print(f"starting {pod_id} ...")
        _request("POST", f"/pods/{pod_id}/action", {"action": command})
        if command in ("start", "restart"):
            _wait_running(pod_id)
            print(_format(_pod(pod_id)))
        else:
            print("stop requested")
    elif command == "gpus":
        data = _request("GET", "/gpus")
        rows = data if isinstance(data, list) else data.get("gpus", [])
        for gpu in rows:
            if isinstance(gpu, dict):
                price = gpu.get("pricePerHr") or gpu.get("securePrice") or gpu.get("communityPrice")
                print(f"{gpu.get('id') or gpu.get('displayName')}: ${price}/h")
    else:
        raise SystemExit("usage: pod_ctl.py {status|list|start|stop|restart|endpoint|gpus}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
