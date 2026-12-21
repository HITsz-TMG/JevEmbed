"""Shared device and dtype selection for local model backends."""

import hashlib
import importlib.util
import sys
import threading

from ..errors import BackendError, ValidationError


_IMPORT_LOCK = threading.RLock()


def load_snapshot_module(path):
    """Load a trusted, pinned module or package without modifying sys.path."""
    name = "_jevembed_" + hashlib.sha256(str(path.absolute()).encode()).hexdigest()[:16]
    with _IMPORT_LOCK:
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module  # Required for relative imports and dataclasses.
            try:
                spec.loader.exec_module(module)
            except BaseException:
                for key in list(sys.modules):
                    if key == name or key.startswith(name + "."):
                        del sys.modules[key]
                raise
        return sys.modules[name]


def resolve_snapshot(config, *, allow_patterns=None):
    """Resolve a local model directory or download one configured snapshot."""
    from pathlib import Path

    root = Path(config.model_name_or_path)
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(config.model_name_or_path, revision=config.revision,
                                      local_files_only=config.local_files_only,
                                      allow_patterns=allow_patterns))
    return root.resolve()


def resolve_device(config, torch):
    device = ("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise BackendError("CUDA was requested but is unavailable")
    return device


def resolve_device_dtype(config, torch, *, reject_float16=False):
    device = resolve_device(config, torch)
    dtype = config.dtype
    if dtype == "auto":
        dtype = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else "float32"
    if reject_float16 and dtype == "float16":
        raise ValidationError("This model can return NaNs in float16; use bfloat16 or float32")
    if device == "cpu" and dtype != "float32":
        raise ValidationError("CPU backend requires dtype=float32 or auto")
    return device, dtype, getattr(torch, dtype)
