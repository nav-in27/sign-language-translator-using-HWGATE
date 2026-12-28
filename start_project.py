import subprocess
import os
import sys
import time
import shutil

# Ensure Windows cp1252 terminal encoding never crashes on unicode
try:
    if hasattr(sys.stdout, "reconfigure"):
        getattr(sys.stdout, "reconfigure")(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        getattr(sys.stderr, "reconfigure")(encoding="utf-8", errors="replace")
except Exception:
    pass


def find_working_python(root_dir):
    """
    Finds a Python interpreter that has torch, onnxruntime, fastapi, and uvicorn installed.
    Searches system paths, known Python 3.11 installs, and virtualenvs.
    """
    candidates = [
        os.path.join(root_dir, ".venv", "Scripts", "python.exe"),
        sys.executable,
        os.path.join(os.path.dirname(root_dir), "isl_recognition", "venv", "Scripts", "python.exe"),
        shutil.which("python"),
    ]

    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        if os.path.exists(cand):
            try:
                res = subprocess.run(
                    [cand, "-c", "import torch, onnxruntime, fastapi, uvicorn; print('READY')"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if res.returncode == 0 and "READY" in res.stdout:
                    return cand
            except Exception:
                continue

    return None


def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    frontend_dir = os.path.join(root_dir, "frontend")

    print("=========================================")
    print("[*] Starting ISL Translator Project (AC-HWGATE)")
    print("=========================================\n")

    # 1. Ensure frontend dependencies exist
    if not os.path.exists(os.path.join(frontend_dir, "node_modules")):
        print("[*] Node modules not found. Installing frontend dependencies...")
        subprocess.run(
            [shutil.which("npm.cmd" if os.name == "nt" else "npm") or "npm", "ci"],
            cwd=frontend_dir,
            check=True,
        )
        print("[+] Frontend dependencies installed!\n")

    # 2. Automatically locate the valid Python environment with AI dependencies
    python_cmd = find_working_python(root_dir)
    if not python_cmd:
        print(
            "[!] CRITICAL ERROR: Could not find a Python interpreter with 'torch', 'onnxruntime', and 'fastapi' installed!"
        )
        print("Please run: pip install torch onnxruntime fastapi uvicorn mediapipe")
        sys.exit(1)

    print(f"[+] Selected AI Python Environment: {python_cmd}\n")

    import urllib.request
    import json

    api_url = "http://127.0.0.1:8000"
    ui_url = "http://127.0.0.1:5173"
    processes = []

    def responds(url, api=False):
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if api:
                    return json.load(resp).get("ready") is True
                return resp.status == 200
        except (OSError, ValueError, AttributeError):
            return False

    def ensure(url, command, cwd, api=False):
        if responds(url, api):
            print(f"[+] Using existing service at {url}")
            return
        task = subprocess.Popen(command, cwd=cwd)
        processes.append(task)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if task.poll() is not None:
                raise RuntimeError(f"Startup failed at {url}, exit status {task.returncode}")
            if responds(url, api):
                return
            time.sleep(0.5)
        raise TimeoutError(f"Service failed its readiness check at {url}")

    try:
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        os.environ.setdefault("MKL_NUM_THREADS", "2")
        ensure(
            api_url + "/health",
            [python_cmd, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000"],
            root_dir,
            True,
        )
        ensure(
            ui_url,
            [
                shutil.which("node") or "node",
                "node_modules/vite/bin/vite.js",
                "--host",
                "127.0.0.1",
                "--port",
                "5173",
                "--strictPort",
            ],
            frontend_dir,
        )
        print(f"[+] Open {ui_url}. Press Ctrl+C to stop the services launched here.", flush=True)
        while processes:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("One of the services stopped unexpectedly")
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping local services")
    finally:
        for task in processes:
            if task.poll() is None:
                task.terminate()
                try:
                    task.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    task.kill()


if __name__ == "__main__":
    main()
