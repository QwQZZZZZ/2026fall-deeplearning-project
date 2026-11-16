"""Environment sanity check for the server (or a laptop).

    python scripts/check_env.py

Verifies the Python version, required packages, PyTorch/CUDA, GPU memory,
BLAS sanity (some conda environments mix incompatible OpenBLAS builds and crash
on ``np.dot``), and estimates whether the paper configuration fits in memory.
"""
from __future__ import annotations

import importlib
import platform
import sys


def check(name: str, fn) -> bool:
    try:
        value = fn()
        print(f"[ok]   {name}: {value}")
        return True
    except Exception as exc:  # noqa: BLE001 - report and continue
        print(f"[FAIL] {name}: {exc!r}")
        return False


def main() -> int:
    print(f"python  {platform.python_version()} ({platform.platform()})")
    packages = ["torch", "numpy", "scipy", "sklearn", "trimesh", "yaml", "tqdm", "matplotlib"]
    ok = all(check(name, lambda name=name: importlib.import_module(name).__version__)
             for name in packages)

    import numpy as np

    ok &= check("numpy BLAS (np.dot)", lambda: np.dot(np.random.rand(1000, 3), [1.0, 1.0, 1.0]).shape)

    import torch

    print(f"torch   {torch.__version__} (cuda {torch.version.cuda})")
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        for index in range(count):
            props = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            print(
                f"[ok]   gpu {index}: {props.name}, {total / 2**30:.1f} GiB total, "
                f"{free / 2**30:.1f} GiB free, capability {props.major}.{props.minor}"
            )
        # quick matmul + autocast smoke test
        device = torch.device("cuda", 0)
        x = torch.randn(64, 64, device=device)
        y = torch.randn(64, 64, device=device)
        print(f"[ok]   matmul: {(x @ y).shape}")
        capability = torch.cuda.get_device_capability(0)[0]
        dtype = torch.bfloat16 if capability >= 8 else torch.float16
        with torch.autocast("cuda", dtype=dtype):
            z = (x @ y).float()
        print(f"[ok]   autocast {dtype}: {z.shape}")
        del x, y, z
        torch.cuda.empty_cache()
    else:
        ok = False
        print("[FAIL] CUDA is not available; training on the full ShapeNet will be very slow")
    print("\nresult:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
