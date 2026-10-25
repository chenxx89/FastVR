"""Per-pipeline memory policy; no process-wide inference mode switches."""

from __future__ import annotations

import gc
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from types import SimpleNamespace

import torch


LOW_MEMORY_MODES = ("auto", "on", "off")
# Decimal GB, like the checkpoint shard limit. A nominal 24 GiB GPU stays off
# even when its driver reserves a small part of the advertised capacity.
LOW_MEMORY_THRESHOLD_BYTES = 24_000_000_000
INFERENCE_DEFAULTS = {
    "denoise_tile_size": 64,
    "denoise_tile_stride": 52,
    "denoise_tile_batch_size": 1,
    "png_workers": 8,
    "png_max_pending": 64,
}
LOW_MEMORY_DEFAULTS = {
    "denoise_tile_size": 32,
    "denoise_tile_stride": 28,
    "denoise_tile_batch_size": 1,
    "png_workers": 1,
    "png_max_pending": 1,
}
_BACKEND_LOCK = threading.RLock()


def validate_low_memory(mode: str) -> str:
    if mode not in LOW_MEMORY_MODES:
        raise ValueError(f"low_memory must be one of {LOW_MEMORY_MODES}, got {mode!r}")
    return mode


@dataclass(frozen=True)
class MemoryPolicy:
    requested: str
    enabled: bool
    device: torch.device
    total_memory: int


def resolve_memory_policy(mode: str = "auto", *, device=None) -> MemoryPolicy:
    """Inspect the selected device's total VRAM, never its free memory."""
    validate_low_memory(mode)
    device = torch.device(device if device is not None else "cuda")
    if device.type != "cuda":
        raise RuntimeError(f"FastVR inference requires a CUDA/ROCm device, got {device}.")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    total = int(torch.cuda.get_device_properties(device).total_memory)
    enabled = mode == "on" or (mode == "auto" and total < LOW_MEMORY_THRESHOLD_BYTES)
    return MemoryPolicy(mode, enabled, device, total)


def low_memory_enabled(pipe) -> bool:
    policy = getattr(pipe, "memory_policy", None)
    return bool(policy is not None and policy.enabled)


def effective_options(options, policy: MemoryPolicy | None):
    """Copy options, preserving explicit tile settings and all off-mode values.

    CLI parsing records which conditional defaults were omitted. Tensor API
    configurations use None for these defaults until the model has been loaded.
    """
    values = vars(options).copy()
    omitted = values.get("_memory_default_options", ())
    enabled = policy is not None and policy.enabled
    defaults = LOW_MEMORY_DEFAULTS if enabled else INFERENCE_DEFAULTS
    for name, default in defaults.items():
        if values.get(name) is None or name in omitted:
            values[name] = default
    if enabled:
        values["streaming"] = True
        values["enable_denoise_tiling"] = True
    # An explicit small tile also needs a compatible default stride.
    if "denoise_tile_stride" in omitted or getattr(options, "denoise_tile_stride", None) is None:
        values["denoise_tile_stride"] = min(
            values["denoise_tile_stride"], values["denoise_tile_size"]
        )
    elif "denoise_tile_size" in omitted or getattr(options, "denoise_tile_size", None) is None:
        size = max(
            values["denoise_tile_size"], values["denoise_tile_stride"]
        )
        # DiT patchifies spatially by 2. A stride-only override must not turn
        # the inferred tile size into an odd, unpatchifiable extent.
        values["denoise_tile_size"] = (size + 1) // 2 * 2
    if values.get("enable_denoise_tiling") and values["denoise_tile_size"] % 2:
        raise ValueError("denoise_tile_size must be a multiple of 2 for DiT spatial patches")
    return SimpleNamespace(**values)


def log_memory_policy(policy: MemoryPolicy) -> None:
    state = "on" if policy.enabled else "off"
    print(
        f"[FastVR] low_memory={policy.requested} -> {state}; "
        f"device={policy.device}, total VRAM={policy.total_memory / 1e9:.2f} GB "
        f"({policy.total_memory / 2**30:.2f} GiB), auto threshold=24 GB",
        flush=True,
    )
    if policy.enabled:
        print(
            "[FastVR] Low-memory inference: sequential checkpoint loading, INT8 "
            "DiT block weights / BF16 compute, streaming + denoise tiling, "
            "bounded VAE convolutions, frame-wise restoration, compact video I/O. "
            "Quantization can affect quality; smaller tiles and reduced overlap "
            "can reduce throughput.",
            flush=True,
        )


def release_memory(pipe) -> None:
    if low_memory_enabled(pipe):
        gc.collect()
        with torch.cuda.device(pipe.memory_policy.device):
            torch.cuda.empty_cache()


@contextmanager
def inference_memory_context(pipe):
    """Use ROCm's immediate convolution lookup without leaking backend flags.

    Backend flags are global in PyTorch. Serialize FastVR sessions on ROCm so
    an off-mode session cannot overlap an on-mode change, and restore on errors.
    Other integrations' full IMAGE batches remain the caller's responsibility.
    """
    if not torch.version.hip:
        yield
        return
    with _BACKEND_LOCK:
        miopen = getattr(torch.backends, "miopen", None)
        if low_memory_enabled(pipe) and miopen is not None and hasattr(miopen, "flags"):
            with miopen.flags(immediate=True):
                yield
        else:
            yield


def with_inference_memory(function):
    """Guard both streaming and full-video public entry points on ROCm."""
    @wraps(function)
    def guarded(pipe, *args, **kwargs):
        with inference_memory_context(pipe):
            return function(pipe, *args, **kwargs)

    return guarded
