# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disallow-untyped-decorators=False
"""Ascend V2 fused Beam Decode, direct operator slicing and real graph replay."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch

from tests.helpers.npu import require_npu

if TYPE_CHECKING:
    from vllm_gr.v1.attention.backends.ascend_v2 import BeamDecodeMetadata

pytestmark = pytest.mark.npu_test
require_npu(allow_module_level=True)
DEVICE = torch.device("npu")
HEADS, KV_HEADS, DIM, STEPS = 4, 2, 128, 8
SCALE = 1 / math.sqrt(DIM)


def _inputs(
    batch: int, width: int, capacity: int
) -> tuple[
    torch.Tensor, list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], BeamDecodeMetadata
]:
    from vllm_gr.v1.attention.backends.ascend_v2 import BeamDecodeMetadata

    generator = torch.Generator().manual_seed(517)

    def sample(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=generator) * 0.5).to(DEVICE, torch.bfloat16)

    query = sample(batch * width, HEADS, DIM)
    current = [sample(batch * width, KV_HEADS, DIM) for _ in range(2)]
    paged = [sample(6, 128, KV_HEADS, DIM) for _ in range(2)]
    banks = [sample(batch, capacity, KV_HEADS, STEPS, DIM) for _ in range(2)]
    metadata = BeamDecodeMetadata(
        block_table=torch.tensor([[3, 1], [5, 2]][:batch], dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.full((batch,), 256, dtype=torch.int32, device=DEVICE),
        prefix_lens_cpu=(256,) * batch,
        suffix_caches={},
        decode_step=0,
        step_tensor=torch.ones(1, dtype=torch.int32, device=DEVICE),
        beam_slots=torch.arange(batch, dtype=torch.int32, device=DEVICE),
    )
    return query, current, paged, banks, metadata


@pytest.mark.parametrize("width", [2, 4])
@pytest.mark.parametrize("step", [0, 1, 3, 7])
def test_xllm_incremental_matches_cascade(width: int, step: int) -> None:
    from vllm_gr.v1.attention.backends.ascend import cascade, xattention

    q, current, paged, banks, meta = _inputs(2, width, width)
    # A short prefix makes an incorrect suffix read length visible at the device tolerance.
    meta.prefix_lens_cpu = (37, 256)
    meta.prefix_lens.copy_(torch.tensor(meta.prefix_lens_cpu, dtype=torch.int32))
    meta.decode_step = step
    meta.step_tensor.fill_(step + 1)
    reference = [bank.clone() for bank in banks]
    expected = cascade.decode(q, *current, paged, *reference, meta, SCALE, torch.empty_like(q))
    actual = xattention.decode(q, *current, paged, *banks, meta, SCALE, torch.empty_like(q))
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=0)
    for got, want in zip(banks, reference, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.parametrize("width", [2, 4])
def test_xllm_submax_width_matches_cascade(width: int) -> None:
    from vllm_gr.ops.npu import beam_ops
    from vllm_gr.v1.attention.backends.ascend import cascade

    q, current, paged, banks, meta = _inputs(1, width, 8)
    live = [bank[:, :width] for bank in banks]
    meta.decode_step = 3
    meta.step_tensor.fill_(4)
    for bank in banks:
        bank[:, width:].fill_(1000)
    expected = cascade.decode(q, *current, paged, *live, meta, SCALE, torch.empty_like(q))
    actual = beam_ops.x_attention(
        q,
        *paged,
        *(bank.flatten(0, 1) for bank in live),
        meta.block_table,
        meta.prefix_lens,
        meta.step_tensor,
        SCALE,
        out=torch.empty_like(q),
    )
    torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=0)


@pytest.mark.l2
def test_xllm_graph_replay_reads_step_prefix_and_pool() -> None:
    from vllm_gr.v1.attention.backends.ascend import cascade, xattention

    batch, width = 2, 4
    q, current, paged, banks, meta = _inputs(batch, width, width)
    history = [bank.cpu() for bank in banks]
    cpu_pages = [plane.cpu().float() for plane in paged]
    cpu_query = q.cpu().float().reshape(batch, width, HEADS, 1, DIM)
    output = torch.empty_like(q)

    def forward() -> None:
        xattention.decode(q, *current, paged, *banks, meta, SCALE, output)

    with torch.inference_mode():
        forward()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode="global"):
            forward()
        # Start the captured graph and the CPU reference from the same pre-capture state.
        for bank, initial in zip(banks, history, strict=True):
            bank.copy_(initial)
        for step, lengths, pages in (
            (0, (37, 256), [[3, 1], [5, 2]]),
            (1, (200, 256), [[4, 3], [2, 0]]),
            (2, (128, 37), [[1, 1], [3, 5]]),
            (0, (37, 256), [[3, 1], [5, 2]]),
        ):
            meta.decode_step = step
            meta.step_tensor.fill_(step + 1)
            meta.prefix_lens_cpu = lengths
            meta.prefix_lens.copy_(torch.tensor(lengths, dtype=torch.int32))
            meta.block_table.copy_(torch.tensor(pages, dtype=torch.int32))
            for bank in banks:
                bank.copy_(bank.roll(1, 1))
            history = [bank.roll(1, 1) for bank in history]
            for bank, token in zip(history, current, strict=True):
                token.neg_()
                bank[:, :, :, step].copy_(token.cpu().reshape(batch, width, KV_HEADS, DIM))
            reference = [bank.clone() for bank in banks]
            expected = cascade.decode(
                q, *current, paged, *reference, meta, SCALE, torch.empty_like(q)
            )
            output.fill_(7)
            graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(output.float(), expected.float(), atol=2e-2, rtol=0)
            for bank, want in zip(banks, history, strict=True):
                torch.testing.assert_close(bank.cpu(), want, atol=0, rtol=0)

            actual = output.cpu().float().reshape(batch, width, HEADS, 1, DIM)
            for request, (length, blocks) in enumerate(zip(lengths, pages, strict=True)):
                kv = []
                for plane, suffix in zip(cpu_pages, history, strict=True):
                    prefix = plane[blocks].flatten(0, 1)[:length].transpose(0, 1)
                    joined = torch.cat(
                        (prefix.expand(width, -1, -1, -1), suffix[request, :, :, : step + 1]),
                        dim=2,
                    )
                    kv.append(joined.repeat_interleave(HEADS // KV_HEADS, dim=1))
                dense = torch.nn.functional.scaled_dot_product_attention(
                    cpu_query[request], kv[0], kv[1], scale=SCALE
                )
                torch.testing.assert_close(actual[request], dense, atol=2e-2, rtol=0)
