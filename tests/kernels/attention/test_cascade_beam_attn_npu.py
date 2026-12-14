# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare V2 paged prefix and packed suffix attention with dense FP32 attention."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any

import torch

try:
    import pytest
except ImportError:  # keeps the module importable without pytest installed
    pytest = None  # type: ignore[assignment,unused-ignore]

# pytest parametrization and torch inference-mode decorators are untyped in
# the strict mypy environment. Keep this exception local to the NPU-only
# test module.
# mypy: disable-error-code="misc"

# Declare the tier before the module-level skip below, so the directory
# default never relabels this NPU suite as gpu_test.
if pytest is not None:
    pytestmark = pytest.mark.npu_test

# ---------------------------------------------------------------------------
# NPU availability. Both `import torch_npu` and `torch.device("npu")` raise
# (ImportError / RuntimeError respectively) on a machine without the Ascend
# stack, which would otherwise abort pytest *collection* for this whole file
# -- not a graceful per-test skip -- and break CI on GPU/CPU-only runners.
# ---------------------------------------------------------------------------
try:
    import torch_npu  # noqa: F401

    DEVICE = torch.device("npu")
    _NPU_STACK_AVAILABLE = True
except (ImportError, RuntimeError) as _npu_import_error:
    DEVICE = None  # type: ignore[assignment,unused-ignore]
    _NPU_STACK_AVAILABLE = False
    if pytest is not None:
        pytest.skip(
            f"Ascend NPU stack is not available: {_npu_import_error}",
            allow_module_level=True,
        )


try:
    from tests.kernels.attention.cascade_beam_attn_utils import (
        NPU_CASES,
        NUM_HEADS,
        BeamAttnInputs,
        iter_beam_segments,
        prepare_inputs,
    )
    from vllm_gr.v1.beam.attention_context import BeamAttentionContext
except ImportError:
    if pytest is not None:
        pytest.skip(
            "beam_attn backend is not supported.",
            allow_module_level=True,
        )
    raise


BF16 = torch.bfloat16
FP16 = torch.float16

# Per-dtype tolerances for the backend-vs-reference comparison.
# bf16 is deliberately loose: the reference accumulates in fp32 while the
# CANN kernel does not, so a correct kernel still differs by ~1e-2.
TOLERANCES: dict[torch.dtype, tuple[float, float]] = {
    BF16: (2e-3, 1e-5),  # (atol, rtol)
    FP16: (1e-3, 1e-5),
}


BEAM_SCENARIOS = NPU_CASES

DTYPES = [BF16, FP16]
BATCH_SIZES = [1, 4]
BEAM_WIDTHS = [16, 32]

# 256 is unsupported on NPU (UNSUPPORTED_TND_HEAD_DIM).
HEAD_SIZE_BLOCKS: dict[int, list[int]] = {
    128: [32, 128],
}


def classify_error(error: Exception) -> str:
    msg = str(error)
    if "not find tilingKey" in msg:
        return "MISSING_TILING_KEY"
    if "inputDataType should be bf16" in msg:
        return "TND_REQUIRES_BF16"
    if "block size" in msg.lower() and "multiple of 128" in msg.lower():
        return "BLOCK_SIZE_MULTIPLE_OF_128"
    if "blockSize must be 128" in msg:
        return "BLOCK_SIZE_MUST_BE_128"
    if "queryD(" in msg and "must be same equal 192/128/64" in msg:
        return "UNSUPPORTED_TND_HEAD_DIM"
    if "block_table shape size is zero" in msg:
        return "EMPTY_BLOCK_TABLE"
    if "error code is 161002" in msg:
        return "TILING_ERROR_161002"
    if "error code is 561002" in msg:
        return "VALIDATION_ERROR_561002"
    return "OTHER_ERROR"


# Classifications that mean "the kernel could not launch this config" --
# a known CANN limitation, NOT a correctness result.
KERNEL_UNSUPPORTED = {
    "MISSING_TILING_KEY",
    "TND_REQUIRES_BF16",
    "BLOCK_SIZE_MULTIPLE_OF_128",
    "BLOCK_SIZE_MUST_BE_128",
    "UNSUPPORTED_TND_HEAD_DIM",
    "EMPTY_BLOCK_TABLE",
}


def short_error(error: Exception) -> str:
    lines = [ln.strip() for ln in str(error).splitlines() if ln.strip()]
    for ln in lines:
        if "not find tilingKey" in ln or "Inner Error" in ln or "queryD(" in ln:
            return ln
    return lines[0] if lines else repr(error)


def dtype_name(dtype: torch.dtype) -> str:
    return {BF16: "bf16", FP16: "fp16"}.get(dtype, str(dtype))


def _bottomright_causal_sdpa(
    q: torch.Tensor,  # (Lq, H, Dq)
    k: torch.Tensor,  # (Lk, H, Dq)  already head-expanded
    v: torch.Tensor,  # (Lk, H, Dv)  already head-expanded
    scale: float,
) -> torch.Tensor:
    q = q.float().transpose(0, 1)  # (H, Lq, Dq)
    k = k.float().transpose(0, 1)  # (H, Lk, Dq)
    v = v.float().transpose(0, 1)  # (H, Lk, Dv)

    scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # (H, Lq, Lk)
    lq, lk = scores.shape[-2], scores.shape[-1]

    qi = torch.arange(lq, device=scores.device).view(lq, 1)
    ki = torch.arange(lk, device=scores.device).view(1, lk)
    allowed = ki <= (lk - lq) + qi  # bottom-right alignment
    scores = scores.masked_fill(~allowed, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)  # (H, Lq, Dv)
    return out.transpose(0, 1)  # (Lq, H, Dv)


def run_reference_attention_torch(inputs: BeamAttnInputs) -> torch.Tensor:
    out = torch.zeros_like(inputs.query)
    group = inputs.query.shape[1] // inputs.num_kv_heads

    for q_ptr, b_uncached, beam_k, beam_v in iter_beam_segments(inputs):
        beam_k = beam_k.repeat_interleave(group, dim=1)  # -> (Lk, H, Dq)
        beam_v = beam_v.repeat_interleave(group, dim=1)

        q_seg = inputs.query[q_ptr : q_ptr + b_uncached]  # (Lq, H, Dq)
        out_seg = _bottomright_causal_sdpa(q_seg, beam_k, beam_v, inputs.scale)
        out[q_ptr : q_ptr + b_uncached] = out_seg.to(out.dtype)

    return out


def run_cascade_beam_attention_npu(inputs: BeamAttnInputs) -> torch.Tensor:
    from vllm_gr.v1.attention.backends.ascend.cascade import decode
    from vllm_gr.v1.attention.backends.ascend_v2 import BeamDecodeMetadata

    keys = inputs.suffix_key
    values = inputs.suffix_value
    rows = inputs.batch_size * inputs.beam_width
    metadata = BeamDecodeMetadata(
        block_table=inputs.block_tables,
        prefix_lens=inputs.seq_lens - inputs.suffix_kv_len,
        prefix_lens_cpu=(inputs.shared_tokens_len,) * inputs.batch_size,
        suffix_caches={},
        decode_step=inputs.suffix_kv_len - 1,
    )
    output = decode(
        inputs.query,
        keys[:, :, -1].reshape(rows, inputs.num_kv_heads, -1),
        values[:, :, -1].reshape(rows, inputs.num_kv_heads, -1),
        (inputs.key_cache, inputs.value_cache),
        keys.transpose(2, 3).contiguous(),
        values.transpose(2, 3).contiguous(),
        metadata,
        inputs.scale,
        torch.empty_like(inputs.query),
    )
    torch.npu.synchronize()
    return output


@dataclass
class CaseSpec:
    name: str
    batch_size: int
    beam_width: int
    scenario: tuple[int, int, int]
    num_query_heads: int
    num_kv_heads: int
    head_size: int
    block_size: int
    dtype: torch.dtype


def _error_stats(backend: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    a = backend.float()
    b = ref.float()
    abs_err = (a - b).abs()
    max_abs = float(abs_err.max().item())
    mean_abs = float(abs_err.mean().item())
    denom = b.abs().clamp_min(1e-6)
    max_rel = float((abs_err / denom).max().item())
    return max_abs, max_rel, mean_abs


def run_case(case: CaseSpec) -> dict[str, object]:
    q_len, kv_len, suffix = case.scenario
    atol, rtol = TOLERANCES[case.dtype]

    row: dict[str, object] = {
        "name": case.name,
        "verdict": "",
        "dtype": dtype_name(case.dtype),
        "head_size": case.head_size,
        "block_size": case.block_size,
        "q_heads": case.num_query_heads,
        "kv_heads": case.num_kv_heads,
        "batch_size": case.batch_size,
        "beam_width": case.beam_width,
        "q_len": q_len,
        "kv_len": kv_len,
        "suffix": suffix,
        "max_abs_err": "",
        "max_rel_err": "",
        "mean_abs_err": "",
        "atol": atol,
        "rtol": rtol,
        "error": "",
    }

    inputs = prepare_inputs(
        batch_size=case.batch_size,
        beam_width=case.beam_width,
        num_heads=case.num_query_heads,
        num_kv_heads=case.num_kv_heads,
        head_size=case.head_size,
        q_seq_len=q_len,
        kv_seq_len=kv_len,
        block_size=case.block_size,
        dtype=case.dtype,
        suffix_kv_len=suffix,
        device=DEVICE,
        context_cls=BeamAttentionContext,
    )

    # Reference first (pure torch, cannot fail the kernel).
    ref = run_reference_attention_torch(inputs)

    # Backend under test — CANN may reject certain configs (missing tiling key,
    # wrong dtype, unsupported head dim …).  Catch those so the test reports a
    # skip instead of an unexpected failure.
    try:
        backend_out = run_cascade_beam_attention_npu(inputs)
    except Exception as e:
        row["verdict"] = classify_error(e)
        row["error"] = short_error(e)
        return row

    max_abs, max_rel, mean_abs = _error_stats(backend_out, ref)
    row["max_abs_err"] = f"{max_abs:.4e}"
    row["max_rel_err"] = f"{max_rel:.4e}"
    row["mean_abs_err"] = f"{mean_abs:.4e}"

    ok = torch.allclose(backend_out.float(), ref.float(), atol=atol, rtol=rtol)
    row["verdict"] = "CORRECT" if ok else "NUMERIC_MISMATCH"
    return row


def build_cases() -> list[CaseSpec]:
    cases: list[CaseSpec] = []
    for dtype in DTYPES:
        for head_size, blocks in HEAD_SIZE_BLOCKS.items():
            for block_size in blocks:
                for qh, kvh in NUM_HEADS:
                    for batch_size in BATCH_SIZES:
                        for beam_width in BEAM_WIDTHS:
                            for scenario in BEAM_SCENARIOS:
                                q, kv, suf = scenario
                                name = (
                                    f"D{head_size}_B{block_size}_"
                                    f"QH{qh}_KVH{kvh}_"
                                    f"bs{batch_size}_bw{beam_width}_"
                                    f"Q{q}_KV{kv}_S{suf}_{dtype_name(dtype)}"
                                )
                                cases.append(
                                    CaseSpec(
                                        name=name,
                                        batch_size=batch_size,
                                        beam_width=beam_width,
                                        scenario=scenario,
                                        num_query_heads=qh,
                                        num_kv_heads=kvh,
                                        head_size=head_size,
                                        block_size=block_size,
                                        dtype=dtype,
                                    )
                                )
    return cases


if pytest is not None:

    @pytest.mark.parametrize("case", build_cases(), ids=lambda c: c.name)  # type: ignore[misc]
    def test_beam_cascade_npu(case: CaseSpec) -> None:
        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            pytest.skip("Ascend NPU is not available")

        torch.manual_seed(0)
        row = run_case(case)
        verdict = row["verdict"]

        if verdict in KERNEL_UNSUPPORTED:
            pytest.skip(f"{verdict}: {row['error']}")

        assert verdict == "CORRECT", (
            f"{case.name}: {verdict} "
            f"(max_abs={row['max_abs_err']}, atol={row['atol']}) {row['error']}"
        )


# The production Ascend block is 128 tokens. Keep the 16-token variant as an
# additional case; only its explicit dtype/block-size capability gaps skip.
LAYOUT_CASES = [(BF16, 128), (FP16, 16)]

# Explicit dtype/block-size capability verdicts. An empty block table (or any
# other kernel error) is a regression in the metadata under test, not a
# capability gap, so it must fail in every variant.
CAPABILITY_UNSUPPORTED = {
    "TND_REQUIRES_BF16",
    "BLOCK_SIZE_MULTIPLE_OF_128",
    "BLOCK_SIZE_MUST_BE_128",
}


def _skip_kernel_unsupported(test: Any) -> Any:
    """Skip only optional dtype/block-size gaps; every other error fails."""

    @functools.wraps(test)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return test(*args, **kwargs)
        except Exception as exc:
            values = dict(zip(("dtype", "block_size"), args))
            values.update(kwargs)
            optional = (values.get("dtype"), values.get("block_size")) != (BF16, 128)
            verdict = classify_error(exc)
            if optional and verdict in CAPABILITY_UNSUPPORTED:
                assert pytest is not None
                pytest.skip(f"{verdict}: {short_error(exc)}")
            raise

    return wrapper


if pytest is not None:

    @pytest.mark.l2
    @pytest.mark.parametrize("dtype,block_size", LAYOUT_CASES)  # type: ignore[misc]
    @torch.inference_mode()
    @_skip_kernel_unsupported
    def test_incremental_forward_append_reorder_matches_dense_npu(
        dtype: torch.dtype, block_size: int
    ) -> None:
        """The production forward appends suffix KV and repeated-parent reorder holds."""
        from types import SimpleNamespace

        from vllm_gr.v1.attention.backends.ascend import cascade
        from vllm_gr.v1.attention.backends.ascend_v2 import (
            AscendBeamAttentionImpl,
            BeamDecodeMetadata,
        )
        from vllm_gr.v1.worker.npu.v2.beam_state import PackedSuffixKV

        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            pytest.skip("Ascend NPU is not available")

        torch.manual_seed(0)

        width, heads, kv_heads, dim, steps = 4, 8, 2, 128, 3
        kv_len = block_size + 2
        prefix_len = kv_len - steps
        inputs = prepare_inputs(
            1,
            width,
            heads,
            kv_heads,
            dim,
            1,
            kv_len,
            block_size,
            dtype,
            suffix_kv_len=steps,
            device=DEVICE,
            context_cls=BeamAttentionContext,
        )
        layer = SimpleNamespace(layer_name="layer")
        pool = PackedSuffixKV(
            ("layer",), 1, width, kv_heads, steps, dim, device=DEVICE, dtype=dtype
        )
        scratch = pool.new_scratch()
        metadata = BeamDecodeMetadata(
            inputs.block_tables,
            inputs.seq_lens - steps,
            pool.caches,
            0,
            prefix_lens_cpu=(prefix_len,),
        )
        impl = object.__new__(AscendBeamAttentionImpl)
        impl._ops, impl.scale = cascade, inputs.scale
        query = torch.randn_like(inputs.query)
        key = torch.randn(width, kv_heads, dim, device=DEVICE, dtype=dtype)
        value = torch.randn_like(key)
        output = torch.empty_like(query)

        prefix_k = inputs.key_cache[inputs.block_tables[0].long()].flatten(0, 1)[:prefix_len]
        prefix_v = inputs.value_cache[inputs.block_tables[0].long()].flatten(0, 1)[:prefix_len]
        prefix_key_cache = inputs.key_cache.clone()
        prefix_value_cache = inputs.value_cache.clone()
        history_k = key.new_empty(width, 0, kv_heads, dim)
        history_v = value.new_empty(width, 0, kv_heads, dim)
        parents = torch.tensor([1, 1, 3, 0], device=DEVICE, dtype=torch.long)
        for step in range(steps):
            metadata.decode_step = step
            query.copy_(torch.randn_like(query))
            key.copy_(torch.randn_like(key))
            value.copy_(torch.randn_like(value))
            history_k = torch.cat((history_k, key[:, None].clone()), dim=1)
            history_v = torch.cat((history_v, value[:, None].clone()), dim=1)
            impl.forward(
                layer=layer,
                query=query,
                key=key,
                value=value,
                kv_cache=(inputs.key_cache, inputs.value_cache),
                attn_metadata=metadata,
                output=output,
            )
            torch.npu.synchronize()
            torch.testing.assert_close(inputs.key_cache, prefix_key_cache, atol=0, rtol=0)
            torch.testing.assert_close(inputs.value_cache, prefix_value_cache, atol=0, rtol=0)
            dense_k = torch.cat((prefix_k[None].expand(width, -1, -1, -1), history_k), dim=1)
            dense_v = torch.cat((prefix_v[None].expand(width, -1, -1, -1), history_v), dim=1)
            dense_k = dense_k.float().repeat_interleave(heads // kv_heads, dim=2)
            dense_v = dense_v.float().repeat_interleave(heads // kv_heads, dim=2)
            weights = torch.einsum("whd,wlhd->whl", query.float(), dense_k) * inputs.scale
            expected = torch.einsum("whl,wlhd->whd", weights.softmax(-1), dense_v)
            tolerance = 4e-3 if dtype == torch.bfloat16 else 5e-4
            torch.testing.assert_close(output.float(), expected, atol=tolerance, rtol=tolerance)
            if step + 1 < steps:
                pool.reorder_to(pool, parents.view(1, -1), scratch)
                history_k = history_k[parents].clone()
                history_v = history_v[parents].clone()
