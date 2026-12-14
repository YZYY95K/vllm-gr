# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Views of KV pages owned and allocated by the official Ascend runner."""

from dataclasses import replace
from functools import wraps

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_gr.platforms.ascend import ASCEND_KV_BLOCK_SIZE


def install_beam_kv_allocation_policy() -> None:
    """Select the official separate K/V allocation for GR attention layers."""
    from vllm_ascend.worker.v2 import attn_utils

    from vllm_gr.config import GRConfig
    from vllm_gr.v1.attention.backends.ascend_v2 import AscendBeamAttentionImpl

    original = attn_utils.requires_contiguous_pa_kv_cache
    if getattr(original, "_gr_beam_kv_policy", False):
        return

    @wraps(original)
    def requires_contiguous(layer, vllm_config, spec):
        impl = getattr(layer, "impl", None)
        if (
            type(impl) is AscendBeamAttentionImpl
            and type(spec) is FullAttentionSpec
            and spec.page_size_bytes == spec.real_page_size_bytes
            and GRConfig.from_vllm_config(vllm_config).beam_max_width is not None
        ):
            return True
        return original(layer, vllm_config, spec)

    setattr(requires_contiguous, "_gr_beam_kv_policy", True)
    attn_utils.requires_contiguous_pa_kv_cache = requires_contiguous


def _beam_spec(config) -> FullAttentionSpec:
    if len(config.kv_cache_groups) != 1:
        raise ValueError("Ascend GR Beam requires one full-attention KV cache group")
    spec = config.kv_cache_groups[0].kv_cache_spec
    if type(spec) is not FullAttentionSpec or spec.block_size != ASCEND_KV_BLOCK_SIZE:
        raise ValueError(
            f"Ascend GR Beam requires a uniform full-attention {ASCEND_KV_BLOCK_SIZE}-token KV layout"
        )
    return spec


def extend_kv_cache(config, extra_blocks: int):
    """Append unscheduled padding pages to the native layer-major allocation."""
    spec = _beam_spec(config)
    page = spec.page_size_bytes
    old_stride = page * config.num_blocks
    new_blocks = config.num_blocks + extra_blocks
    new_stride = page * new_blocks
    tensors = []
    for tensor in config.kv_cache_tensors:
        layers = len(tensor.layers)
        if (
            tensor.offset
            or tensor.host_resident
            or tensor.block_stride != page
            or (layers > 1 and tensor.layer_stride != old_stride)
            or tensor.size != old_stride * layers
        ):
            raise ValueError("Ascend GR Prefill graphs require layer-major native KV pages")
        tensors.append(replace(tensor, size=new_stride * layers, layer_stride=new_stride))
    return replace(config, num_blocks=new_blocks, kv_cache_tensors=tensors)


class BeamKVCache:
    def __init__(self, config, caches, physical_blocks: int) -> None:
        spec = _beam_spec(config)
        self.block_size = spec.block_size
        self.num_blocks = config.num_blocks
        self.caches = {}
        shape = (physical_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
        for name in config.kv_cache_groups[0].layer_names:
            native = caches[name]
            pair = native.unbind(0) if isinstance(native, torch.Tensor) else native
            if len(pair) != 2 or any(
                tuple(cache.shape) != shape or not cache.is_contiguous() for cache in pair
            ):
                observed = [(tuple(cache.shape), cache.stride()) for cache in pair]
                raise ValueError(
                    f"Expected two contiguous native BNH KV views of shape {shape} for {name}, "
                    f"got shape/strides {observed}"
                )
            self.caches[name] = pair

    def apply_scheduler_updates(self, frame) -> None:
        zero = getattr(frame, "new_block_ids_to_zero", None)
        copies = getattr(frame, "kv_cache_block_copies", None)
        if not zero and not copies:
            return
        device = next(iter(self.caches.values()))[0].device
        zero_ids = torch.tensor(zero, dtype=torch.long, device=device) if zero else None
        if copies:
            src = torch.tensor([item.src_block_id for item in copies], device=device)
            dst = torch.tensor([item.dst_block_id for item in copies], device=device)
        for pair in self.caches.values():
            for cache in pair:
                if zero_ids is not None:
                    cache.index_fill_(0, zero_ids, 0)
                if copies:
                    cache.index_copy_(0, dst, cache.index_select(0, src))
