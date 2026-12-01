"""Run MLX, the agent API and Streamlit together; Ctrl+C stops this stack."""

import os
import shutil
import socket
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "agent-service-toolkit"
MODEL_PROJECT = ROOT.parent / "finetune"
MODEL = ROOT.parent / "models/Qwen3-4B-4bit"


def wait_ready(process, url, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Service exited ({process.returncode}); see .local/logs/"
            )
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Service did not become ready: {url}")


def main():
    uv = shutil.which("uv")
    if not uv or not MODEL.is_dir() or not (ROOT / ".venv/bin/python").exists():
        raise RuntimeError(
            "Run uv sync --frozen --python 3.12 and download the MLX model first"
        )
    adapter = MODEL_PROJECT / "outputs/adapters/qwen3-4b-finance"
    has_adapter = (adapter / "adapters.safetensors").is_file()
    ports = (8080, 8081, 8501, 8082) if has_adapter else (8080, 8081, 8501)
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    logs = ROOT / ".local/logs"
    logs.mkdir(parents=True, exist_ok=True)
    services = [
        (
            "mlx",
            [
                uv,
                "run",
                "--project",
                str(MODEL_PROJECT),
                "--frozen",
                "mlx_lm.server",
                "--model",
                str(MODEL),
                "--host",
                "127.0.0.1",
                "--port",
                "8081",
                "--max-tokens",
                "1024",
                "--chat-template-args",
                '{"enable_thinking":false}',
            ],
            "http://127.0.0.1:8081/v1/models",
        ),
        (
            "api",
            [str(ROOT / ".venv/bin/python"), "src/run_service.py"],
            "http://127.0.0.1:8080/health",
        ),
        (
            "ui",
            [
                str(ROOT / ".venv/bin/streamlit"),
                "run",
                str(ROOT.parent / "workbench/app.py"),
                "--server.address",
                "127.0.0.1",
                "--server.port",
                "8501",
                "--server.headless",
                "true",
                "--browser.gatherUsageStats",
                "false",
            ],
            "http://127.0.0.1:8501/_stcore/health",
        ),
    ]
    if has_adapter:
        tuned = services[0][1].copy()
        tuned[tuned.index("8081")] = "8082"
        tuned.extend(["--adapter-path", str(adapter)])
        services.insert(1, ("mlx-finance", tuned, "http://127.0.0.1:8082/v1/models"))
    children = []
    handles = []
    try:
        for name, command, url in services:
            handle = (logs / f"{name}.log").open("a")
            handles.append(handle)
            env = os.environ.copy()
            env["FINANCE_WORKBENCH"] = "1"
            child = subprocess.Popen(
                command, cwd=ROOT, stdout=handle, stderr=handle, env=env
            )
            children.append(child)
            wait_ready(child, url)
            print(f"{name} ready: {url} (PID {child.pid})", flush=True)
        print(
            "Open http://127.0.0.1:8501 — Ctrl+C to stop all three services.",
            flush=True,
        )
        while True:
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError(
                        "A service exited; stopping the local stack. See .local/logs/"
                    )
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping local stack...", flush=True)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
