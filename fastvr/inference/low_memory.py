"""Inference-only bounded checkpoint loading, weight storage and VAE workspaces."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import types

import torch
import torch.nn.functional as F


VAE_WORKSPACE_BYTES = 256 * 1024 * 1024
_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def _read_header(path):
    """Read only safetensors metadata, avoiding mmap of multi-GB shards."""
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header: {path}")
        length = struct.unpack("<Q", prefix)[0]
        if length > 100 * 1024 * 1024 or length > os.fstat(stream.fileno()).st_size - 8:
            raise ValueError(f"Invalid safetensors header length: {path}")
        header = json.loads(stream.read(length))
        data_start = 8 + length
        data_size = os.fstat(stream.fileno()).st_size - data_start
    specs = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        dtype = _DTYPES.get(spec["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported checkpoint dtype {spec['dtype']} for {name}")
        shape = spec["shape"]
        start, end = spec["data_offsets"]
        size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if (
            any(not isinstance(d, int) or d < 0 for d in shape)
            or not 0 <= start <= end <= data_size
            or end - start != size
        ):
            raise ValueError(f"Invalid tensor shape/offsets for {name} in {path}")
        specs[name] = spec
    # Safetensors requires dense, non-overlapping data covering the whole file.
    cursor = 0
    for spec in sorted(specs.values(), key=lambda value: value["data_offsets"]):
        start, end = spec["data_offsets"]
        if start != cursor:
            raise ValueError(f"Overlapping or non-contiguous safetensors data: {path}")
        cursor = end
    if cursor != data_size:
        raise ValueError(f"Incomplete safetensors data: {path}")
    return data_start, specs


def _checkpoint_metadata(paths):
    shards = []
    combined = {}
    for path in paths:
        data_start, specs = _read_header(path)
        duplicate = combined.keys() & specs.keys()
        if duplicate:
            raise ValueError(f"Duplicate tensor(s) across DiT shards: {sorted(duplicate)}")
        combined.update(specs)
        shards.append((path, data_start, specs))
    return shards, combined


def _int8_linear(module, value):
    # Weight-only quantization: GEMM and activations remain BF16, without a
    # persistent dequantized copy or a platform-specific INT8 kernel dependency.
    weight = module.weight.to(torch.bfloat16) * module._weight_scale
    return F.linear(value, weight, module.bias)


def _store_parameter(model, name, tensor):
    parent, _, leaf = name.rpartition(".")
    module = model.get_submodule(parent) if parent else model
    if name.startswith("blocks.") and leaf == "weight" and isinstance(module, torch.nn.Linear):
        scale = tensor.abs().amax(dim=1, keepdim=True).float().clamp_min_(1e-8).div_(127)
        quantized = tensor.float().div_(scale).round_().clamp_(-127, 127).to(torch.int8)
        module.register_buffer("_weight_scale", scale.to(torch.bfloat16))
        module.forward = types.MethodType(_int8_linear, module)
        tensor = quantized
    module._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)


@torch.no_grad()
def _load_parameters(model, shards, *, device):
    expected = dict(model.named_parameters())
    loaded = set()
    for path, data_start, specs in shards:
        with open(path, "rb") as stream:
            for name, spec in specs.items():
                if (
                    name not in expected or name in loaded
                    or tuple(spec["shape"]) != tuple(expected[name].shape)
                ):
                    raise ValueError(f"Unexpected or mismatched DiT tensor: {name}")
                start, end = spec["data_offsets"]
                stream.seek(data_start + start)
                data = bytearray(end - start)
                if stream.readinto(data) != len(data):
                    raise ValueError(f"Truncated checkpoint tensor: {name} in {path}")
                tensor = torch.frombuffer(data, dtype=_DTYPES[spec["dtype"]]).reshape(spec["shape"])
                tensor = tensor.to(device=device, dtype=torch.bfloat16, copy=True)
                _store_parameter(model, name, tensor)
                loaded.add(name)
                del tensor, data
        print(f"[FastVR] Sequentially loaded {os.path.basename(path)}", flush=True)
    if loaded != expected.keys():
        raise ValueError(f"Missing DiT tensors: {sorted(expected.keys() - loaded)}")
    model.eval().requires_grad_(False)


def load_low_memory_dit(paths, *, device):
    from accelerate import init_empty_weights
    from diffsynth.configs import MODEL_CONFIGS
    from fastvr.models.wan_video_dit import WanModel

    shards, specs = _checkpoint_metadata(paths)
    # Match DiffSynth's key/shape hash using headers only, without its mmap loader.
    keys = []
    for name, spec in specs.items():
        keys.extend((name, name + ":" + "_".join(map(str, spec["shape"]))))
    model_hash = hashlib.md5(",".join(sorted(keys)).encode("utf-8")).hexdigest()
    configs = [
        config for config in MODEL_CONFIGS
        if config.get("model_name") == "wan_video_dit"
        and config.get("model_hash") == model_hash
        and not config.get("state_dict_converter")
    ]
    if len(configs) != 1:
        raise ValueError(f"Unsupported FastVR DiT architecture for low-memory loading: {model_hash}")
    with init_empty_weights():
        model = WanModel(**configs[0]["extra_kwargs"])
    _load_parameters(model, shards, device=device)
    return model


def _bounded_conv2d(module, value):
    """Split depthwise channels or output rows with exact convolution halos.

    The budget bounds estimated im2col storage, not backend workspace or total
    live memory. One output row/channel is the minimum indivisible operation.
    """
    kh, kw = module.kernel_size
    if (kh, kw) == (1, 1) or module.padding_mode != "zeros" or isinstance(module.padding, str):
        return torch.nn.Conv2d.forward(module, value)
    batch, channels, height, width = value.shape
    sy, sx = module.stride
    py, px = module.padding
    dy, dx = module.dilation
    out_h = (height + 2 * py - dy * (kh - 1) - 1) // sy + 1
    out_w = (width + 2 * px - dx * (kw - 1) - 1) // sx + 1
    budget = module._fastvr_workspace_bytes
    element_bytes = max(value.element_size(), 4)
    estimated = batch * channels * kh * kw * out_h * out_w * element_bytes
    if estimated <= budget:
        return torch.nn.Conv2d.forward(module, value)
    output = value.new_empty((batch, module.out_channels, out_h, out_w))
    if module.groups == channels == module.out_channels:
        chunk = max(1, budget // (batch * kh * kw * out_h * out_w * element_bytes))
        for start in range(0, channels, chunk):
            stop = min(start + chunk, channels)
            bias = module.bias[start:stop] if module.bias is not None else None
            output[:, start:stop] = F.conv2d(
                value[:, start:stop].contiguous(), module.weight[start:stop], bias,
                module.stride, module.padding, module.dilation, stop - start,
            )
    else:
        rows = max(1, budget // (batch * channels * kh * kw * out_w * element_bytes))
        for start in range(0, out_h, rows):
            stop = min(start + rows, out_h)
            first = start * sy - py
            last = (stop - 1) * sy - py + dy * (kh - 1) + 1
            tile = value[:, :, max(0, first):min(height, last)]
            tile = F.pad(tile, (px, px, max(0, -first), max(0, last - height)))
            output[:, :, start:stop] = F.conv2d(
                tile, module.weight, module.bias, module.stride, 0,
                module.dilation, module.groups,
            )
    return output


def _restore_one_frame(decoder, video):
    return torch.cat([
        decoder._fastvr_original_restore(video[:, :, index:index + 1])
        for index in range(video.shape[2])
    ], dim=2)


def configure_vae_memory(vae, *, enabled: bool):
    """Change only this VAE instance; disabling restores its original methods."""
    count = 0
    for module in vae.modules():
        if not isinstance(module, torch.nn.Conv2d):
            continue
        if enabled:
            if not hasattr(module, "_fastvr_original_forward"):
                module._fastvr_original_forward = module.forward
                module.forward = types.MethodType(_bounded_conv2d, module)
            module._fastvr_workspace_bytes = VAE_WORKSPACE_BYTES
            count += 1
        elif hasattr(module, "_fastvr_original_forward"):
            module.forward = module._fastvr_original_forward
            del module._fastvr_original_forward, module._fastvr_workspace_bytes
    decoder = vae.decoder
    if enabled and not hasattr(decoder, "_fastvr_original_restore"):
        decoder._fastvr_original_restore = decoder._restore_output
        decoder._restore_output = types.MethodType(_restore_one_frame, decoder)
    elif not enabled and hasattr(decoder, "_fastvr_original_restore"):
        decoder._restore_output = decoder._fastvr_original_restore
        del decoder._fastvr_original_restore
    if enabled:
        print(
            f"[FastVR] VAE memory: {count} bounded convolutions "
            "(estimated im2col budget 256 MiB), frame-wise restoration",
            flush=True,
        )
    return vae
