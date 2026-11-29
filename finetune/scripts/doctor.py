"""Verify the local Python environment and Metal computation."""

import json
import platform
from importlib.metadata import version

import mlx.core as mx

if __name__ == "__main__":
    assert platform.machine() == "arm64", "Use a native Apple Silicon Python"
    assert mx.metal.is_available(), "Metal GPU is unavailable"
    assert mx.sum(mx.arange(10)).item() == 45
    print(json.dumps({
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "device": str(mx.default_device()),
        "packages": {p: version(p) for p in ["mlx", "mlx-lm", "transformers", "fastapi"]},
    }, indent=2))
