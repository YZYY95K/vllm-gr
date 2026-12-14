# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""Numerical coverage for the NPU prefill attention primitives on the device."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

try:
    import torch_npu  # noqa: F401
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"torch-npu is not installed: {exc}", allow_module_level=True)

if not hasattr(torch, "npu") or not torch.npu.is_available():
    pytest.skip("Ascend NPU is not available", allow_module_level=True)

from vllm_gr.v1.attention.backends.ascend_v2 import (
    AscendAttentionMetadata,
    AscendBeamAttentionImpl,
)
from vllm_gr.v1.worker.npu.v2.acl_graph import PrefillGraph  # noqa: E402

pytestmark = pytest.mark.npu_test

DEVICE = torch.device("npu")
DTYPE = torch.bfloat16
NUM_HEADS = 8
NUM_KV_HEADS = 8
HEAD_DIM = 128
BLOCK_SIZE = 128
SCALE = HEAD_DIM**-0.5
TOLERANCE = 2e-2


@pytest.fixture(scope="module")
def causal_mask() -> torch.Tensor:
    return torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8).to(DEVICE)


def _causal_reference(
    query: torch.Tensor,
    full_keys: list[torch.Tensor],
    full_values: list[torch.Tensor],
    query_lengths: tuple[int, ...],
    context_lengths: tuple[int, ...],
) -> torch.Tensor:
    """FP32 causal attention of each request over its context and fresh tokens."""
    expected = torch.empty(sum(query_lengths), NUM_HEADS, HEAD_DIM)
    start = 0
    for query_length, context_length, keys, values in zip(
        query_lengths, context_lengths, full_keys, full_values, strict=True
    ):
        scores = (
            torch.einsum("qhd,khd->hqk", query[start : start + query_length].float(), keys.float())
            * SCALE
        )
        visible = torch.arange(context_length + query_length)[None, :] <= (
            context_length + torch.arange(query_length)[:, None]
        )
        scores = scores.masked_fill(~visible, float("-inf"))
        expected[start : start + query_length] = torch.einsum(
            "hqk,khd->qhd", scores.softmax(-1), values.float()
        )
        start += query_length
    return expected


def _paged_batch(
    query_lengths: tuple[int, ...],
    context_lengths: tuple[int, ...],
    first_page: int,
    num_pages: int,
) -> SimpleNamespace:
    """Complete CPU cache reference with shuffled pages and unused-slot sentinels."""
    torch.manual_seed(611 + first_page)
    total = sum(query_lengths)
    kv_lengths = [q + c for q, c in zip(query_lengths, context_lengths, strict=True)]
    pages = [-(-length // BLOCK_SIZE) for length in kv_lengths]
    assert first_page + sum(pages) <= num_pages
    order = torch.randperm(num_pages - first_page)[: sum(pages)] + first_page
    table = torch.zeros(len(query_lengths), max(pages), dtype=torch.int32)
    key_cache = torch.full((num_pages, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM), -3.0, dtype=DTYPE)
    value_cache = torch.full_like(key_cache, 3.0)
    full_keys, full_values = [], []
    used = 0
    for request, length in enumerate(kv_lengths):
        table[request, : pages[request]] = order[used : used + pages[request]]
        used += pages[request]
        rows = torch.arange(length)
        blocks = table[request, rows // BLOCK_SIZE].long()
        keys = torch.randn(length, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE) * 0.3
        values = torch.randn(length, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE) * 0.3
        key_cache[blocks, rows % BLOCK_SIZE] = keys
        value_cache[blocks, rows % BLOCK_SIZE] = values
        full_keys.append(keys)
        full_values.append(values)
    query = torch.randn(total, NUM_HEADS, HEAD_DIM, dtype=DTYPE) * 0.3
    starts = [0]
    for query_length in query_lengths:
        starts.append(starts[-1] + query_length)
    return SimpleNamespace(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        table=table,
        full_keys=full_keys,
        full_values=full_values,
        query_lengths=query_lengths,
        context_lengths=context_lengths,
        kv_lengths=kv_lengths,
        starts=starts,
        total=total,
    )


def _forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cache: tuple[torch.Tensor, torch.Tensor] | None,
    metadata: AscendAttentionMetadata,
    output: torch.Tensor,
) -> None:
    impl = object.__new__(AscendBeamAttentionImpl)
    impl.num_heads, impl.num_kv_heads, impl.scale = NUM_HEADS, NUM_KV_HEADS, SCALE
    assert impl.forward(None, query, key, value, cache, metadata, output) is output


def _bsnd_inputs(
    lengths: tuple[int, ...], padded_length: int, causal_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, AscendAttentionMetadata]:
    """Right-padded fresh K/V per request plus the BSND attention metadata."""
    torch.manual_seed(3 + sum(lengths))
    tokens = len(lengths) * padded_length
    query = torch.randn(tokens, NUM_HEADS, HEAD_DIM, dtype=DTYPE) * 0.5
    key = torch.randn(tokens, NUM_KV_HEADS, HEAD_DIM, dtype=DTYPE) * 0.5
    value = torch.randn_like(key)
    empty = torch.empty(0, device=DEVICE, dtype=torch.int32)
    graph = PrefillGraph(
        "BSND", tokens, len(lengths), empty, empty, empty, empty, empty, padded_length
    )
    metadata = AscendAttentionMetadata(
        tuple(range(0, tokens + 1, padded_length)), lengths, None, None, causal_mask, graph
    )
    return query, key, value, metadata


def _bsnd_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lengths: tuple[int, ...],
    padded: int,
) -> list[tuple[slice, torch.Tensor]]:
    rows_and_expected = []
    for request, length in enumerate(lengths):
        rows = slice(request * padded, request * padded + length)
        scores = torch.einsum("qhd,khd->hqk", query[rows].float(), key[rows].float()) * SCALE
        visible = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
        scores = scores.masked_fill(~visible, float("-inf"))
        expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), value[rows].float())
        rows_and_expected.append((rows, expected))
    return rows_and_expected


@pytest.mark.l2
@pytest.mark.parametrize(
    ("query_lengths", "context_lengths", "padding"),
    [
        ((300,), (0,), 0),
        ((1, 300), (256, 0), 0),
        ((200,), (512,), 0),
        ((700, 1300, 64), (0, 0, 0), 0),
        ((300,), (0,), 37),
    ],
)
def test_prefill_attention_scatter_and_output_view(
    causal_mask: torch.Tensor,
    query_lengths: tuple[int, ...],
    context_lengths: tuple[int, ...],
    padding: int,
) -> None:
    """Paged TND prefill attends over cached context plus fresh tokens.

    A decode row (q_len=1) with cached context beside a fresh prompt, and a
    prompt whose earlier tokens are cached, must both equal the reference.
    The output view ends at the last real row; the backing tail keeps its sentinel.
    """
    batch = _paged_batch(query_lengths, context_lengths, first_page=0, num_pages=24)
    query = torch.cat([batch.query, torch.full((padding, NUM_HEADS, HEAD_DIM), 9.0, dtype=DTYPE)])
    query = query.to(DEVICE)
    key_cache = batch.key_cache.to(DEVICE, copy=True)
    value_cache = batch.value_cache.to(DEVICE, copy=True)
    output = torch.full_like(query, 7.0)
    slots = torch.cat(
        [
            batch.table[i, torch.arange(c, c + q) // BLOCK_SIZE].long() * BLOCK_SIZE
            + torch.arange(c, c + q) % BLOCK_SIZE
            for i, (c, q) in enumerate(zip(context_lengths, query_lengths, strict=True))
        ]
    ).to(DEVICE)
    # Only the device cache starts without the current tokens.
    for plane in (key_cache, value_cache):
        plane.view(-1, NUM_KV_HEADS, HEAD_DIM).index_fill_(0, slots, 0)
    fresh = [
        torch.cat([v[c:] for v, c in zip(source, context_lengths, strict=True)]).to(DEVICE)
        for source in (batch.full_keys, batch.full_values)
    ]
    metadata = AscendAttentionMetadata(
        tuple(batch.starts), tuple(batch.kv_lengths), batch.table.to(DEVICE), slots, causal_mask
    )
    _forward(
        query[: batch.total],
        fresh[0],
        fresh[1],
        (key_cache, value_cache),
        metadata,
        output[: batch.total],
    )
    torch.npu.synchronize()
    torch.testing.assert_close(key_cache.cpu(), batch.key_cache, atol=0, rtol=0)
    torch.testing.assert_close(value_cache.cpu(), batch.value_cache, atol=0, rtol=0)
    expected = _causal_reference(
        batch.query, batch.full_keys, batch.full_values, query_lengths, context_lengths
    )
    actual = output.cpu()
    torch.testing.assert_close(actual[: batch.total].float(), expected, atol=TOLERANCE, rtol=0)
    if padding:
        assert torch.all(actual[batch.total :] == 7.0)


@pytest.mark.l2
@pytest.mark.parametrize(
    ("lengths", "padded_length"), [((5, 8), 8), ((37, 64), 64), ((3, 7, 8), 8)]
)
def test_prefill_attention_bsnd_matches_reference(
    causal_mask: torch.Tensor, lengths: tuple[int, ...], padded_length: int
) -> None:
    """BSND prefill equals per-request causal attention over the fresh K/V.

    Padding keys past a request's length are causal-masked, so only real rows
    carry meaning; every output row, padded or not, must stay finite.
    """
    query, key, value, metadata = _bsnd_inputs(lengths, padded_length, causal_mask)
    output = torch.full_like(query, 7.0).to(DEVICE)
    args = (query.to(DEVICE), key.to(DEVICE), value.to(DEVICE))
    _forward(*args, None, metadata, output)
    torch.npu.synchronize()
    actual = output.cpu()
    for rows, expected in _bsnd_reference(query, key, value, lengths, padded_length):
        torch.testing.assert_close(actual[rows].float(), expected, atol=TOLERANCE, rtol=0)
    assert torch.isfinite(actual.float()).all()


@pytest.mark.l2
def test_prefill_attention_bsnd_graph_replay_reads_refreshed_inputs(
    causal_mask: torch.Tensor,
) -> None:
    """A captured BSND prefill replays over refreshed inputs without task updates."""
    lengths, padded_length = (5, 8), 8
    query, key, value, metadata = _bsnd_inputs(lengths, padded_length, causal_mask)
    query, key, value = (tensor.to(DEVICE) for tensor in (query, key, value))
    output = torch.full_like(query, 7.0)

    def run() -> None:
        _forward(query, key, value, None, metadata, output)

    with torch.inference_mode():
        for _ in range(2):
            run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, capture_error_mode="global"):
            run()
        for _ in range(3):
            query.mul_(0.5).add_(0.03125)
            key.add_(0.001953125)
            value.sub_(0.001953125)
            output.fill_(7.0)
            graph.replay()
            torch.npu.synchronize()
            replayed = output.clone()
            output.fill_(7.0)
            run()
            torch.npu.synchronize()
            torch.testing.assert_close(replayed.cpu(), output.cpu(), atol=0, rtol=0)
            assert not torch.any(replayed == 7.0)
