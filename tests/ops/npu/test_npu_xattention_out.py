# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""CPU contracts for the optional, isolated XAttention output binding."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from typing import Any, NamedTuple
from unittest.mock import Mock

import pytest

from tests.helpers.optional_npu import (
    XATTENTION_OUT_REQUIRED_ENV,
    skip_or_fail_unavailable,
)
from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

ROOT = REPO_ROOT


class Device(NamedTuple):
    type: str


class Tensor:
    def __init__(
        self: Any,
        shape: Any = (2, 4, 8),
        *,
        dtype: Any = "bf16",
        device: Any = "npu",
        contiguous: Any = True,
        storage: Any = None,
        value: Any = None,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = device if isinstance(device, Device) else Device(device)
        self.contiguous = contiguous
        self.storage_id = id(self) if storage is None else storage
        self.value = value
        self.copies: list[Any] = []
        self.writes: list[Any] = []

    def is_contiguous(self: Any) -> Any:
        return self.contiguous

    def untyped_storage(self: Any) -> Any:
        return SimpleNamespace(data_ptr=lambda: self.storage_id)

    def copy_(self: Any, other: Any) -> Any:
        self.copies.append(other)
        self.value = other.value
        return self

    def __getitem__(self: Any, index: Any) -> Any:
        assert isinstance(index, slice)
        stop = self.shape[0] if index.stop is None else index.stop
        start = 0 if index.start is None else index.start
        return Tensor(
            (stop - start, *self.shape[1:]),
            dtype=self.dtype,
            device=self.device.type,
            contiguous=self.contiguous,
            storage=self.storage_id,
        )

    def __setitem__(self: Any, index: Any, value: Any) -> Any:
        self.writes.append((index, value))


def load_file(path: Any, name: Any, monkeypatch: Any) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def environment(monkeypatch: Any) -> Any:
    torch = ModuleType("torch")  # type: Any
    torch.Tensor = Tensor
    torch.int32 = "int32"
    torch.tensor = lambda values, **kw: Tensor((len(values),), value=values, **kw)
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name in ("vllm_gr", "vllm_gr.ops", "vllm_gr.ops.npu"):
        package = ModuleType(name)  # type: Any
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    native = SimpleNamespace(x_attention=Mock(return_value=Tensor(value=9)))
    loader = ModuleType("vllm_gr.ops.npu._xllm_loader")  # type: Any
    loader.custom_ops = lambda: native
    loader.has_op = lambda name: True
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    optional = ModuleType("vllm_gr.ops.npu._xattention_out")  # type: Any
    optional.get_x_attention_out = Mock(return_value=None)
    optional.x_attention_out_available = Mock(return_value=True)
    monkeypatch.setitem(sys.modules, optional.__name__, optional)
    module = load_file(ROOT / "vllm_gr/ops/npu/beam_ops.py", "_out_contract_ops", monkeypatch)
    inputs = tuple(Tensor() for _ in range(7)) + (Tensor((1,), dtype="int32"),)
    return SimpleNamespace(ops=module, native=native, optional=optional, inputs=inputs)


def test_direct_out_preserves_storage_and_abi_without_copy(environment: Any) -> None:
    env = environment
    output = Tensor(storage=123)
    operation = Mock(side_effect=lambda *args: setattr(args[-1], "value", 7))
    env.optional.get_x_attention_out.return_value = operation
    result = env.ops.x_attention(*env.inputs, out=output)
    assert result is output and output.value == 7 and (output.storage_id == 123)
    assert output.copies == []
    args = operation.call_args.args
    assert args[:6] == env.inputs[:6]
    assert args[6] is None and args[7] is env.inputs[6] and (args[8] is env.inputs[7])
    assert args[9] == 0.0 and args[10] is output
    env.native.x_attention.assert_not_called()


def test_missing_addon_uses_original_kernel_and_one_copy(environment: Any) -> None:
    env = environment
    output = Tensor()
    assert env.ops.x_attention(*env.inputs, out=output) is output
    env.native.x_attention.assert_called_once()
    assert output.copies == [env.native.x_attention.return_value] and output.value == 9


def test_no_out_preserves_original_allocating_api(environment: Any) -> None:
    env = environment
    assert env.ops.x_attention(*env.inputs) is env.native.x_attention.return_value
    env.native.x_attention.assert_called_once()
    env.optional.get_x_attention_out.assert_not_called()


def test_native_partial_write_failure_is_not_retried(environment: Any) -> None:
    env = environment
    output = Tensor()
    error = RuntimeError("partial native output")

    def failing(*args: Any) -> Any:
        args[-1].value = 123
        raise error

    operation = Mock(side_effect=failing)
    env.optional.get_x_attention_out.return_value = operation
    with pytest.raises(RuntimeError) as caught:
        env.ops.x_attention(*env.inputs, out=output)
    assert caught.value is error and output.value == 123 and (output.copies == [])
    operation.assert_called_once()
    env.native.x_attention.assert_not_called()


@pytest.mark.parametrize("change", ["shape", "dtype", "device", "contiguous"])
def test_invalid_output_fails_before_native_dispatch(environment: Any, change: Any) -> None:
    env = environment
    output = Tensor()
    setattr(
        output,
        change,
        {"shape": (1, 4, 8), "dtype": "fp32", "device": Device("cpu"), "contiguous": False}[change],
    )
    with pytest.raises(ValueError):
        env.ops.x_attention(*env.inputs, out=output)
    env.native.x_attention.assert_not_called()
    env.optional.get_x_attention_out.assert_not_called()


@pytest.mark.parametrize("input_index", range(8))
def test_output_cannot_alias_any_input_allocation(environment: Any, input_index: Any) -> None:
    env = environment
    output = Tensor(storage=env.inputs[input_index].storage_id)
    with pytest.raises(ValueError, match="share storage"):
        env.ops.x_attention(*env.inputs, out=output)
    env.native.x_attention.assert_not_called()
    env.optional.get_x_attention_out.assert_not_called()


@pytest.mark.parametrize("packed", [False, True])
def test_v2_decode_passes_native_rows_and_aliases_output(packed: bool, monkeypatch: Any) -> None:
    import torch

    from vllm_gr.v1.attention.backends.ascend import xattention

    rows, width, dim = 4, 2, 8
    query, key, value = torch.randn(rows, 4, dim).split((2, 1, 1), dim=1)
    if not packed:
        query, key, value = (x.contiguous() for x in (query, key, value))
    kv = torch.randn(2, 3, 16, 1, dim)
    banks = torch.randn(2, 2, width, 1, 3, dim)
    meta = SimpleNamespace(
        block_table=torch.tensor([[2], [1]], dtype=torch.int32),
        prefix_lens=torch.tensor([4, 9], dtype=torch.int32),
        decode_step=1,
        step_tensor=torch.tensor([2], dtype=torch.int32),
        beam_slots=torch.arange(2, dtype=torch.int32),
    )
    destination = torch.full((rows + 1, 2, dim), -1.0)
    out = destination[:rows]
    cache = Mock()
    op = Mock(side_effect=lambda *args, out: out.copy_(args[0] + 1))
    monkeypatch.setattr(xattention.beam_ops, "cache_unshared_kv", cache)
    monkeypatch.setattr(xattention.beam_ops, "x_attention", op)
    assert xattention.decode(query, key, value, kv, *banks, meta, 0.5, out) is out
    cache.assert_called_once()
    op.assert_called_once()
    args = op.call_args.args
    for actual, expected in zip(
        (args[0], *cache.call_args.args[2:4]), (query, key, value), strict=True
    ):
        assert actual.is_contiguous()
        assert (actual.data_ptr() == expected.data_ptr()) is (not packed)
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(
        args[1:8], (*kv, *banks, meta.block_table, meta.prefix_lens, meta.step_tensor), strict=True
    ):
        assert actual.data_ptr() == expected.data_ptr()
    assert cache.call_args.args[-2] is meta.beam_slots
    assert cache.call_args.args[-1] is meta.step_tensor
    assert op.call_args.kwargs["out"] is out
    torch.testing.assert_close(out, query + 1)
    assert (destination[rows:] == -1).all()


@pytest.mark.parametrize("invalid", ["step", "value", "prefix", "table", "query", "suffix"])
def test_v2_invalid_geometry_precedes_cache_mutation(invalid: str, monkeypatch: Any) -> None:
    import torch

    from vllm_gr.v1.attention.backends.ascend import xattention

    q = torch.empty(4, 1, 8)
    bank = torch.empty(2, 2, 1, 2, 8)
    meta = SimpleNamespace(
        block_table=torch.empty(1 if invalid == "table" else 2, 1),
        prefix_lens=torch.empty(1 if invalid == "prefix" else 2),
        decode_step=2 if invalid == "step" else 0,
        step_tensor=None,
        beam_slots=None,
    )
    cache, attention = Mock(), Mock()
    monkeypatch.setattr(xattention.beam_ops, "cache_unshared_kv", cache)
    monkeypatch.setattr(xattention.beam_ops, "x_attention", attention)
    with pytest.raises(ValueError, match="capacity|geometry"):
        xattention.decode(
            q[:1] if invalid == "query" else q,
            q,
            q[:1] if invalid == "value" else q,
            (q, q),
            bank,
            bank[:1] if invalid == "suffix" else bank,
            meta,
            0.5,
            q.clone(),
        )
    cache.assert_not_called()
    attention.assert_not_called()


@pytest.mark.parametrize("required", [False, True])
def test_missing_optional_binding_is_required_or_optional(required: bool, monkeypatch: Any) -> None:
    monkeypatch.setenv(XATTENTION_OUT_REQUIRED_ENV, "1" if required else "0")
    expected = pytest.fail.Exception if required else pytest.skip.Exception
    with pytest.raises(expected, match="missing optional binding"):
        skip_or_fail_unavailable(
            "missing optional binding", required_env=XATTENTION_OUT_REQUIRED_ENV
        )
