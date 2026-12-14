# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Layout and device guards for NPU attention views and direct shared KV."""

from __future__ import annotations

import importlib
import importlib.util
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_gr.v1.attention.backends.cuda.beam_attn import CudaBeamAttentionImpl


def _metadata(rows: int) -> SimpleNamespace:
    return SimpleNamespace(
        prefix_rows_are_identity=True,
        is_beam_decode=True,
        std_indices=None,
        num_actual_tokens=rows,
        num_prefix_indices=rows,
        prefix_indices=torch.arange(rows, dtype=torch.int64),
    )


def test_cuda_forward_keeps_original_kv_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.v1.attention.backends import beam_attn_gpu

    calls: dict[str, torch.Tensor] = {}

    def cache(*args: Any, **_kwargs: Any) -> None:
        calls["key"], calls["value"] = args[2:4]

    def forbid_select(*_args: Any) -> torch.Tensor:
        raise AssertionError("the CUDA forward must not call an NPU row selector")

    execution = SimpleNamespace(
        cache_unshared_kv=cache,
        cascade_attention=lambda **_kwargs: None,
        select_beam_rows=forbid_select,
    )
    for name, function in vars(execution).items():
        monkeypatch.setattr(beam_attn_gpu, name, function, raising=False)
    pool = SimpleNamespace(unshared_key=torch.empty(1), unshared_value=torch.empty(1))
    session = SimpleNamespace(
        is_active=True,
        pools=[pool],
        slot=0,
        decode_step=0,
        context=SimpleNamespace(decode_step_buf=None),
    )
    metadata = _metadata(4)
    metadata.beam_session = session
    metadata.suffix_max_q_len = 1
    impl = object.__new__(CudaBeamAttentionImpl)
    impl.kv_sharing_target_layer_name = None
    impl.kv_cache_dtype = "auto"
    impl.sliding_window = (-1, -1)
    impl.scale = 0.5
    impl.logits_soft_cap = 0.0
    impl.vllm_flash_attn_version = 3
    impl.prefill_flash_attn_version = impl.vllm_flash_attn_version
    impl.sinks = None
    impl.alibi_slopes = None
    query = torch.zeros(4, 2, 4)
    key = torch.arange(16).reshape(4, 1, 4).float()
    value = key + 100
    output = torch.empty_like(query)
    returned = impl.forward(
        layer=SimpleNamespace(_beam_pool_index=0),
        query=query,
        key=key,
        value=value,
        kv_cache=(torch.empty(1), torch.empty(1)),
        attn_metadata=metadata,
        output=output,
    )
    assert returned is output
    for name, original in (("key", key), ("value", value)):
        assert calls[name].data_ptr() != original.data_ptr()
        torch.testing.assert_close(calls[name], original)


def _native_modules() -> tuple[Any, Any]:
    torch_npu = pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU is not available")
    from vllm_gr.ops.npu import beam_ops

    if not beam_ops.is_available():
        pytest.skip("xllm-ops is not available")
    module = importlib.import_module("vllm_gr.v1.attention.backends.ascend.xattention")
    return torch_npu, module


@pytest.mark.npu_test  # type: ignore[misc]
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    "batch_size,beam_width,heads,kv_heads",
    [(1, 128, 16, 8), (4, 128, 16, 8), (1, 32, 8, 8), (4, 32, 8, 8)],
)
def test_npu_direct_shared_kv_attention_and_graph_replay_are_exact(
    dtype: torch.dtype,
    batch_size: int,
    beam_width: int,
    heads: int,
    kv_heads: int,
) -> None:
    """Compare direct paged reads with the prior gather/remap at real replay.

    Nonzero-offset dense caches and duplicate, unsorted page IDs must remain
    valid as lengths cross page boundaries. This covers operator/graph
    behavior; allocator selection and full-model parity are separate checks.
    """
    _torch_npu, module = _native_modules()
    from vllm_gr.ops.npu import beam_ops

    device = torch.device("npu")
    rows, dim = batch_size * beam_width, 128
    num_blocks, block_size, table_width = 7, 128, 32
    torch.manual_seed(2029 + batch_size)
    # Rank-4/5 factories can choose NCHW/NCDHW on Ascend even when logical
    # strides are dense. Match the native allocator's unblocked ABI before
    # taking offset views; a later format conversion could erase the offset.
    storage_key = _torch_npu.npu_format_cast(
        torch.randn(10, block_size, kv_heads, dim, dtype=dtype, device=device) * 0.1, 2
    )
    storage_value = _torch_npu.npu_format_cast(torch.randn_like(storage_key) * 0.1, 2)
    shared_key, shared_value = storage_key[2:9], storage_value[2:9]
    assert shared_key.is_contiguous() and shared_value.is_contiguous()
    assert shared_key.storage_offset() > 0 and shared_value.storage_offset() > 0
    assert _torch_npu.get_npu_format(shared_key) == 2
    assert _torch_npu.get_npu_format(shared_value) == 2
    table_cpu = (
        torch.arange(batch_size * table_width, dtype=torch.int32).reshape(batch_size, table_width)
        * 3
        + 1
    ) % num_blocks
    table_cpu[:, :3] = torch.tensor(
        [[5, 2, 5], [3, 1, 3], [6, 0, 2], [1, 6, 1]][:batch_size], dtype=torch.int32
    )
    table = table_cpu.to(device)
    lengths_cpu = torch.tensor([127, 128, 129, 257][:batch_size], dtype=torch.int32)
    lengths = lengths_cpu.to(device)
    blocks = torch.arange(batch_size, dtype=torch.int32, device=device)
    step = torch.ones(1, dtype=torch.int32, device=device)
    packed = torch.randn(rows, heads + 2 * kv_heads, dim, dtype=dtype, device=device) * 0.1
    query, key, value = packed.split((heads, kv_heads, kv_heads), dim=1)
    pools = [
        (
            _torch_npu.npu_format_cast(
                torch.zeros(batch_size, beam_width, kv_heads, 3, dim, dtype=dtype, device=device), 2
            ),
            _torch_npu.npu_format_cast(
                torch.zeros(batch_size, beam_width, kv_heads, 3, dim, dtype=dtype, device=device), 2
            ),
        )
        for _ in range(2)
    ]
    for pool_key, pool_value in pools:
        assert _torch_npu.get_npu_format(pool_key) == 2
        assert _torch_npu.get_npu_format(pool_value) == 2
    from vllm_gr.v1.attention.backends.ascend_v2 import BeamDecodeMetadata

    metadata = BeamDecodeMetadata(
        block_table=table,
        prefix_lens=lengths,
        prefix_lens_cpu=tuple(lengths_cpu.tolist()),
        suffix_caches={},
        decode_step=0,
        step_tensor=step,
        beam_slots=blocks,
    )
    candidate_output = torch.empty_like(query)
    eager_output = torch.empty_like(query)

    def run(
        mode: int, pool: tuple[torch.Tensor, torch.Tensor], destination: torch.Tensor | None = None
    ) -> torch.Tensor:
        pool_key, pool_value = pool
        if mode == 0:
            beam_ops.cache_unshared_kv(
                pool_key, pool_value, key.contiguous(), value.contiguous(), blocks, step
            )
            indices = table.flatten().long()
            gathered_key = shared_key.index_select(0, indices)
            gathered_value = shared_value.index_select(0, indices)
            remapped = torch.arange(table.numel(), device=device, dtype=torch.int32).view_as(table)
            return beam_ops.x_attention(
                query.contiguous(),
                gathered_key,
                gathered_value,
                pool_key.view(rows, kv_heads, 3, dim),
                pool_value.view(rows, kv_heads, 3, dim),
                remapped,
                lengths,
                step,
            )
        output = candidate_output if destination is None else destination
        returned = module.decode(
            query,
            key,
            value,
            (shared_key, shared_value),
            pool_key,
            pool_value,
            metadata,
            dim**-0.5,
            output,
        )
        assert returned is output
        return output

    with torch.inference_mode():
        for mode in (0, 1):
            for _ in range(2):
                run(mode, pools[mode])
        torch.npu.synchronize()
        graphs, outputs = [], []
        for mode in (0, 1):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                output = run(mode, pools[mode])
            graphs.append(graph)
            outputs.append(output)
        inputs = (shared_key, shared_value, table, lengths, query, key, value, step)
        addresses = tuple(tensor.data_ptr() for tensor in inputs)
        # Eager and replay start with the same history in separate storage.
        for pool_key, pool_value in pools:
            pool_key.zero_()
            pool_value.zero_()
        eager_pools = [(k.clone(), v.clone()) for k, v in pools]
        expected_k, expected_v = (torch.zeros_like(plane, device="cpu") for plane in pools[0])
        for iteration in range(3):
            shared_key.copy_(torch.randn_like(shared_key) * (0.1 + iteration * 0.03))
            shared_value.copy_(torch.randn_like(shared_value) * 0.1)
            table.copy_((table_cpu + 2 * iteration + 1) % num_blocks)
            if batch_size == 1:
                lengths.fill_((127, 129, 257)[iteration])
            else:
                lengths.copy_(lengths_cpu.roll(iteration))
            query.copy_(torch.randn_like(query) * 0.1)
            key.copy_(torch.randn_like(key) * 0.1)
            value.copy_(torch.randn_like(value) * 0.1)
            slot = iteration % 2
            step.fill_(1 + slot)
            for bank, token in ((expected_k, key), (expected_v, value)):
                bank[:, :, :, slot].copy_(
                    token.cpu().reshape(batch_size, beam_width, kv_heads, dim)
                )
            eager_control = run(0, eager_pools[0])
            # Use a separate output so eager execution cannot pre-populate
            # the captured candidate's destination and hide a broken replay.
            eager_candidate = run(1, eager_pools[1], eager_output)
            for output in outputs:
                output.fill_(float("nan"))
            for graph in graphs:
                graph.replay()
            torch.npu.synchronize()

            assert addresses == tuple(tensor.data_ptr() for tensor in inputs)
            torch.testing.assert_close(eager_control, eager_candidate, rtol=0, atol=0)
            torch.testing.assert_close(outputs[0], eager_control, rtol=0, atol=0)
            torch.testing.assert_close(outputs[1], eager_control, rtol=0, atol=0)
            for replay_k, replay_v in pools:
                torch.testing.assert_close(replay_k.cpu(), expected_k, rtol=0, atol=0)
                torch.testing.assert_close(replay_v.cpu(), expected_v, rtol=0, atol=0)


pytestmark = pytest.mark.cpu_test
