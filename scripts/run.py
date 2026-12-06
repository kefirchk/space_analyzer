"""Single entry point for Space Analyzer."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _env():
    env = os.environ.copy()
    current = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + current if current else "")
    return env


def _preflight():
    from backend.app.core.config import settings

    artifact = Path(settings.clip_artifact_path)
    if not artifact.is_absolute():
        artifact = ROOT / artifact
    weights = (
        list(artifact.glob("*.safetensors")) + list(artifact.glob("pytorch_model*.bin"))
        if artifact.exists()
        else []
    )
    print("[startup] Project root:", ROOT)
    print("[startup] Model artifact:", artifact)
    if settings.clip_model_version == "finetuned" and not weights:
        print(
            "[startup][WARNING] Fine-tuned weights are missing. Search/classification using the fine-tuned model will be unavailable."
        )
        print(
            "[startup] Add model.safetensors to the configured artifact directory; no silent fallback will be performed."
        )
    try:
        from backend.app.services.mongo_access import mongo_status

        print("[startup] MongoDB:", mongo_status())
    except Exception as exc:
        print("[startup][WARNING] MongoDB status unavailable:", exc)


def command(name):
    if name == "backend":
        return [
            PYTHON,
            "-m",
            "uvicorn",
            "backend.app.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ]
    if name == "frontend":
        return [
            PYTHON,
            "-m",
            "http.server",
            "5173",
            "--bind",
            "127.0.0.1",
            "--directory",
            str(ROOT / "frontend" / "web"),
        ]
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description="Run Space Analyzer")
    parser.add_argument("service", choices=["all", "backend", "frontend"], nargs="?", default="all")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    _preflight()
    names = ["backend", "frontend"] if args.service == "all" else [args.service]
    children = []
    try:
        for name in names:
            cmd = command(name)
            print(f"[{name}] {' '.join(cmd)}", flush=True)
            children.append((name, subprocess.Popen(cmd, cwd=ROOT, env=_env())))
            time.sleep(1)
        if "frontend" in names and not args.no_browser:
            webbrowser.open("http://127.0.0.1:5173")
        print("Space Analyzer running. Ctrl+C to stop.", flush=True)
        while True:
            for name, proc in children:
                code = proc.poll()
                if code is not None:
                    print(f"[{name}] exited: {code}")
                    return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        for _, p in children:
            if p.poll() is None:
                p.terminate()
        for _, p in children:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
