"""Environment verification for DeepShield.

Run with ``python -m deepshield.doctor`` or ``make doctor``.  Exits non-zero
when any required capability is missing, so CI and phase gates fail loudly.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from deepshield.config import (
    DATA_DIR,
    MAX_BATCH_SIZE,
    MODELS_DIR,
    USE_AMP,
    YUNET_SHA256,
    ensure_dirs,
    resolve_tool,
)

STATUS_OK = "OK"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"


@dataclass
class Check:
    """One doctor check result."""

    name: str
    status: str
    detail: str


def _run(cmd: list[str], timeout: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def check_python() -> Check:
    version = sys.version_info
    if version < (3, 11):
        return Check("python", STATUS_FAIL, f"{platform.python_version()} (need >=3.11)")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    suffix = "venv" if in_venv else "system interpreter"
    return Check("python", STATUS_OK, f"{platform.python_version()} ({suffix})")


def check_tools() -> list[Check]:
    checks: list[Check] = []
    for name in ("ffmpeg", "ffprobe", "exiftool"):
        path = resolve_tool(name)
        if path is None:
            checks.append(Check(f"tool:{name}", STATUS_FAIL, "not found on PATH"))
            continue
        flag = "-ver" if name == "exiftool" else "-version"
        try:
            result = _run([path, flag])
            first_line = (result.stdout or result.stderr).splitlines()[0][:100]
            checks.append(Check(f"tool:{name}", STATUS_OK, f"{path} | {first_line}"))
        except (OSError, subprocess.SubprocessError) as exc:
            checks.append(Check(f"tool:{name}", STATUS_FAIL, f"{path} | {exc}"))
    return checks


def check_cuda() -> list[Check]:
    checks: list[Check] = []
    try:
        import torch
    except ImportError as exc:
        return [Check("torch", STATUS_FAIL, str(exc))]

    checks.append(Check("torch", STATUS_OK, f"{torch.__version__} | CUDA {torch.version.cuda}"))
    if not torch.cuda.is_available():
        checks.append(
            Check(
                "cuda",
                STATUS_FAIL,
                "torch.cuda.is_available() is False; install a CUDA 12.8+ wheel",
            )
        )
        return checks

    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    arch_list = torch.cuda.get_arch_list()
    checks.append(Check("cuda", STATUS_OK, f"{name} | compute capability {capability}"))
    if "sm_120" not in arch_list:
        checks.append(
            Check("sm_120", STATUS_FAIL, f"not in torch arch list: {arch_list}")
        )
    else:
        checks.append(Check("sm_120", STATUS_OK, "present in torch arch list"))

    try:
        started = time.perf_counter()
        left = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        right = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
        product = left @ right
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        if not bool(torch.isfinite(product).all()):
            raise RuntimeError("non-finite matmul output")
        checks.append(Check("cuda:matmul", STATUS_OK, f"fp16 2048^2 finite in {elapsed:.0f} ms"))
    except Exception as exc:  # hardware smoke test must report the real error
        checks.append(Check("cuda:matmul", STATUS_FAIL, f"{type(exc).__name__}: {exc}"))
        return checks

    try:
        from torchvision.models import efficientnet_b0

        model = efficientnet_b0().cuda().train()
        batch = torch.randn(2, 3, 224, 224, device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = model(batch)
            loss = output.float().sum()
        loss.backward()
        grads_ok = all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in model.parameters()
        )
        if not grads_ok:
            raise RuntimeError("non-finite gradients")
        checks.append(
            Check(
                "cuda:efficientnet",
                STATUS_OK,
                f"fp16 forward/backward finite | amp={USE_AMP} | max_batch={MAX_BATCH_SIZE}",
            )
        )
    except Exception as exc:
        checks.append(
            Check("cuda:efficientnet", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
        )
    return checks


def check_yunet() -> Check:
    from deepshield.core.face import ensure_yunet_model, sha256_file

    try:
        path = ensure_yunet_model(download=False)
    except Exception as exc:
        return Check("yunet", STATUS_FAIL, f"{type(exc).__name__}: {exc}")
    digest = sha256_file(path)
    if digest != YUNET_SHA256:
        return Check("yunet", STATUS_FAIL, f"hash mismatch at {path}")
    try:
        import cv2

        cv2.FaceDetectorYN.create(str(path), "", (320, 320))
    except Exception as exc:
        return Check("yunet", STATUS_FAIL, f"load failed: {exc}")
    return Check("yunet", STATUS_OK, f"{path} | sha256 verified")


def check_dependencies() -> list[Check]:
    checks: list[Check] = []
    modules = (
        "cv2",
        "PIL",
        "numpy",
        "sklearn",
        "matplotlib",
        "plotly",
        "streamlit",
        "bcrypt",
        "reportlab",
        "pandas",
        "timm",
        "transformers",
        "c2pa",
    )
    for module in modules:
        try:
            imported = __import__(module)
            version = getattr(imported, "__version__", "?")
            checks.append(Check(f"import:{module}", STATUS_OK, str(version)))
        except Exception as exc:
            checks.append(Check(f"import:{module}", STATUS_FAIL, f"{type(exc).__name__}: {exc}"))
    return checks


def check_database() -> Check:
    try:
        from deepshield.core.db import init_db

        path = init_db()
        return Check("sqlite", STATUS_OK, f"{path}")
    except Exception as exc:
        return Check("sqlite", STATUS_FAIL, f"{type(exc).__name__}: {exc}")


def check_writable_dirs() -> Check:
    ensure_dirs()
    try:
        for directory in (DATA_DIR, MODELS_DIR):
            probe = Path(directory) / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        return Check("dirs", STATUS_OK, f"data={DATA_DIR} models={MODELS_DIR}")
    except OSError as exc:
        return Check("dirs", STATUS_FAIL, str(exc))


def run_checks() -> list[Check]:
    """Run every check in a stable order."""
    checks: list[Check] = [check_python()]
    checks.extend(check_cuda())
    checks.extend(check_tools())
    checks.append(check_yunet())
    checks.extend(check_dependencies())
    checks.append(check_database())
    checks.append(check_writable_dirs())
    return checks


def print_checks(checks: list[Check]) -> None:
    width = max(len(check.name) for check in checks)
    for check in checks:
        print(f"[{check.status:<4}] {check.name:<{width}}  {check.detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the DeepShield environment")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)

    checks = run_checks()
    failures = [check for check in checks if check.status == STATUS_FAIL]
    if args.json:
        print(
            json.dumps(
                {
                    "ok": not failures,
                    "checks": [asdict(check) for check in checks],
                },
                indent=2,
            )
        )
    else:
        print_checks(checks)
        print()
        if failures:
            print(f"FAILED: {len(failures)} check(s). Fix the items marked FAIL.")
        else:
            print("All required checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
