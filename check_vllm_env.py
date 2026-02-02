#!/usr/bin/env python3
import ctypes
import os
import sys

report = []
report.append(f"Python executable: {sys.executable}")
report.append(f"Python version: {sys.version.split()[0]}")
report.append(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', '')}")

try:
    import torch  # pylint: disable=import-outside-toplevel
except Exception as exc:  # pragma: no cover
    report.append(f"PyTorch import failed: {exc}")
    torch = None
else:
    report.append(f"PyTorch version: {torch.__version__}")
    try:
        report.append(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            report.append(f"CUDA device count: {torch.cuda.device_count()}")
            for idx in range(torch.cuda.device_count()):
                report.append(f"GPU {idx}: {torch.cuda.get_device_name(idx)}")
    except Exception as exc:  # pragma: no cover
        report.append(f"PyTorch CUDA probe failed: {exc}")

cuda_status = "unavailable"
try:
    libcuda = ctypes.CDLL("libcuda.so")
except OSError as exc:  # pragma: no cover
    report.append(f"libcuda load failed: {exc}")
else:
    cu_init = libcuda.cuInit
    cu_init.restype = ctypes.c_int
    status = cu_init(0)
    cuda_status = str(status)
    report.append(f"cuInit(0) return code: {status}")

try:
    import vllm  # pylint: disable=import-outside-toplevel
except Exception as exc:  # pragma: no cover
    report.append(f"vLLM import failed: {exc}")
    vllm = None
else:
    report.append(f"vLLM version: {vllm.__version__}")

print("\n".join(report))

if __name__ == "__main__":
    pass
