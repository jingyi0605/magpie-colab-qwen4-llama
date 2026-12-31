#!/usr/bin/env python3
"""Bootstrap Unsloth Qwen4-35B-A3B on Colab G4/L4 with official llama.cpp CUDA prebuilt binaries."""

import argparse
import glob
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

LLAMA_DIR = pathlib.Path("/content/llama_bin")
MODEL_DIR = pathlib.Path("/content/models/Qwen4-35B-A3B-GGUF")
SPEC_FILE = pathlib.Path("/content/llama_boot_spec.json")
LOG_FILE = pathlib.Path("/content/llama_server.log")


def emit(stage: str, **kwargs) -> None:
    payload = {"stage": stage, **kwargs}
    print(f"BOOT_EVENT:{json.dumps(payload, ensure_ascii=False)}", flush=True)


def check_health(port: int, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def detect_gpu() -> tuple[str, int]:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("未检测到 NVIDIA GPU")
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    name = parts[0]
    vram_mb = int(float(parts[1])) if len(parts) > 1 else 0
    return name, vram_mb


def find_llama_server() -> pathlib.Path | None:
    if not LLAMA_DIR.exists():
        return None
    for p in LLAMA_DIR.rglob("llama-server"):
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def get_llama_env(server_path: pathlib.Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_dirs = [str(server_path.parent), str(LLAMA_DIR)]
    for p in LLAMA_DIR.rglob("*.so*"):
        d = str(p.parent)
        if d not in lib_dirs:
            lib_dirs.append(d)
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([prev] if prev else []))
    return env


def ensure_llama_server() -> tuple[pathlib.Path, dict[str, str]]:
    existing = find_llama_server()
    if existing:
        return existing, get_llama_env(existing)

    emit("installing_llama", detail="downloading ggml-org/llama.cpp Ubuntu CUDA 12 prebuilt")
    raw = subprocess.check_output(
        ["curl", "-fsSL", "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"],
        text=True,
    )
    releases = json.loads(raw)
    bin_asset = None
    cudart_asset = None
    chosen_tag = ""
    for rel in releases:
        assets = rel.get("assets", [])
        b = next(
            (
                a
                for a in assets
                if "bin-ubuntu-cuda-12" in a["name"]
                and "x64" in a["name"]
                and not a["name"].startswith("cudart-")
            ),
            None,
        )
        c = next(
            (
                a
                for a in assets
                if a["name"].startswith("cudart-")
                and "ubuntu-cuda-12" in a["name"]
                and "x64" in a["name"]
            ),
            None,
        )
        if b:
            chosen_tag = rel.get("tag_name", "")
            bin_asset = b
            cudart_asset = c
            break

    if not bin_asset:
        raise RuntimeError("未在 ggml-org/llama.cpp Releases 找到 Ubuntu CUDA 12 x64 预编译包")

    if LLAMA_DIR.exists():
        shutil.rmtree(LLAMA_DIR)
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)

    for asset in [a for a in (bin_asset, cudart_asset) if a]:
        arc = LLAMA_DIR / asset["name"]
        subprocess.run(["curl", "-fsSL", asset["browser_download_url"], "-o", str(arc)], check=True)
        with tarfile.open(arc, "r:*") as tf:
            tf.extractall(LLAMA_DIR)
        arc.unlink()

    server = find_llama_server()
    if not server:
        raise RuntimeError("解压后未找到 llama-server 可执行文件")

    env = get_llama_env(server)
    chk = subprocess.run([str(server), "--list-devices"], env=env, capture_output=True, text=True)
    if chk.returncode != 0 or "CUDA" not in (chk.stdout + chk.stderr).upper():
        raise RuntimeError(f"llama-server 未识别 CUDA 设备: {(chk.stdout + chk.stderr).strip()[:300]}")

    emit("llama_installed", detail=f"{chosen_tag}")
    return server, env


def ensure_hf_download(repo: str, quant: str, enable_vision: bool) -> tuple[str, str | None]:
    emit("downloading_model", detail=f"{repo} ({quant})", quant=quant)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_transfer"],
        check=True,
    )
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import snapshot_download

    patterns = [f"{quant}/*"]
    if enable_vision:
        patterns.append("mmproj-BF16.gguf")

    snapshot_download(repo_id=repo, allow_patterns=patterns, local_dir=str(MODEL_DIR))

    matches = sorted(glob.glob(str(MODEL_DIR / quant / "*-00001-of-*.gguf")))
    if not matches:
        matches = sorted(glob.glob(str(MODEL_DIR / quant / "*.gguf")))
    if not matches:
        raise RuntimeError(f"未在 {MODEL_DIR / quant} 找到 GGUF 分片文件")

    mmproj = str(MODEL_DIR / "mmproj-BF16.gguf") if enable_vision and (MODEL_DIR / "mmproj-BF16.gguf").exists() else None
    return matches[0], mmproj


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--model-repo", default="unsloth/Qwen4-35B-A3B-GGUF")
    parser.add_argument("--model-alias", default="Qwen4-35B-A3B")
    parser.add_argument("--g4-quant", default="UD-Q6_K")
    parser.add_argument("--g4-ctx", type=int, default=262144)
    parser.add_argument("--l4-quant", default="UD-Q3_K_XL")
    parser.add_argument("--l4-ctx", type=int, default=32768)
    parser.add_argument("--vision", dest="vision", action="store_true", default=True)
    parser.add_argument("--no-vision", dest="vision", action="store_false")
    parser.add_argument("--thinking", dest="thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", dest="thinking", action="store_false")
    args = parser.parse_args()

    gpu_name, vram_mb = detect_gpu()
    high_vram = vram_mb >= 38000
    quant = args.g4_quant if high_vram else args.l4_quant
    ctx_size = args.g4_ctx if high_vram else args.l4_ctx

    spec = {
        "repo": args.model_repo,
        "alias": args.model_alias,
        "quant": quant,
        "ctx": ctx_size,
        "vision": args.vision,
        "thinking": args.thinking,
        "port": args.port,
    }

    emit("gpu_detected", gpu=gpu_name, vram_mb=vram_mb, quant=quant, ctx=ctx_size, detail=f"{gpu_name} ({vram_mb} MiB)")

    # Reuse already-healthy llama-server if running with identical config.
    if check_health(args.port, timeout=1.5) and SPEC_FILE.exists():
        try:
            prev = json.loads(SPEC_FILE.read_text())
            if prev == spec:
                emit("ready", gpu=gpu_name, vram_mb=vram_mb, quant=quant, ctx=ctx_size, detail="reused running llama-server")
                return 0
        except Exception:
            pass

    server_bin, llama_env = ensure_llama_server()
    model_file, mmproj_file = ensure_hf_download(args.model_repo, quant, args.vision)

    # Stop any previous llama-server before launching fresh instance.
    subprocess.run(["pkill", "-f", "llama-server"], check=False)
    time.sleep(1)

    cmd = [
        str(server_bin),
        "--model", model_file,
        "--alias", args.model_alias,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--ctx-size", str(ctx_size),
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--flash-attn", "on",
        "--parallel", "1",
        "--n-gpu-layers", "all",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-ot", "per_layer_token_embd=CPU",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
    ]
    if mmproj_file:
        cmd += ["--mmproj", mmproj_file]
    if args.thinking:
        cmd += ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0"]
    else:
        cmd += ["--reasoning", "off", "--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "1.5"]

    emit("loading_model", gpu=gpu_name, quant=quant, ctx=ctx_size, detail=f"{quant} ctx={ctx_size} vision={bool(mmproj_file)}")

    # Launch fully detached so SSH returns immediately once /health is 200.
    with open(LOG_FILE, "wb") as log_f:
        proc = subprocess.Popen(
            cmd,
            env=llama_env,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    for sec in range(240):
        if proc.poll() is not None:
            tail = LOG_FILE.read_text(errors="replace")[-1200:] if LOG_FILE.exists() else ""
            raise RuntimeError(f"llama-server 启动失败 (exit {proc.returncode}): {tail}")
        if check_health(args.port, timeout=1.5):
            SPEC_FILE.write_text(json.dumps(spec, indent=2))
            emit("ready", gpu=gpu_name, vram_mb=vram_mb, quant=quant, ctx=ctx_size, detail=f"loaded in {sec}s")
            return 0
        time.sleep(1)

    tail = LOG_FILE.read_text(errors="replace")[-1200:] if LOG_FILE.exists() else ""
    raise RuntimeError(f"llama-server 等待 /health 超时 (240s): {tail}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        emit("error", detail=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
