# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Contracts for the built-in CUDA and NPU integrations."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode

from tests.helpers.ascend_platform import AscendGRPlatform
from tests.helpers.cuda_platform import CudaGRPlatform
from tests.helpers.gr_config import table_constraint
from vllm_gr.config import GRAttentionBackend, GRConfig
from vllm_gr.config.models import DeploymentOptions

cuda = CudaGRPlatform()
npu = AscendGRPlatform()


@pytest.mark.l1  # type: ignore[misc]
def test_cuda_encoder_only_runner_uses_native_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        pytest.skip("CUDA native classes required")
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_gr.v1.worker.cuda.worker import CudaGRWorker

    worker = object.__new__(CudaGRWorker)
    worker.vllm_config = SimpleNamespace(is_mm_encoder_only=True)
    native_factory = mock.Mock()
    monkeypatch.setattr(Worker, "_make_model_runner", native_factory)
    assert worker._make_model_runner() is native_factory.return_value
    native_factory.assert_called_once_with()


def test_cuda_runtime_patch_is_noop() -> None:
    assert cuda.prepare_gr_engine() == 0


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    (
        "batch_sizes",
        "max_num_seqs",
        "active_limit",
        "prefill_enabled",
        "mode",
        "backend",
        "extensible",
    ),
    [
        pytest.param((4,), 4, None, True, CUDAGraphMode.FULL, "CUSTOM", False, id="full-multi"),
        pytest.param((1,), 4, None, True, CUDAGraphMode.FULL, "CUSTOM", True, id="full-single"),
        pytest.param(
            (4,), 4, None, False, CUDAGraphMode.FULL, "CUSTOM", True, id="prefill-disabled"
        ),
        pytest.param((4,), 4, None, True, CUDAGraphMode.PIECEWISE, "CUSTOM", True, id="piecewise"),
        pytest.param((4,), 4, None, True, CUDAGraphMode.FULL, None, True, id="native-attention"),
        pytest.param(
            (1, 2, 4), 1, None, True, CUDAGraphMode.FULL, "CUSTOM", True, id="capacity-one"
        ),
        pytest.param(
            (1, 2, 4), 8, 1, True, CUDAGraphMode.FULL, "CUSTOM", True, id="active-limit-one"
        ),
        pytest.param(
            (4,), 2, None, True, CUDAGraphMode.FULL, "CUSTOM", True, id="case-over-capacity"
        ),
        pytest.param(
            (1, 2, 4), 2, None, True, CUDAGraphMode.FULL, "CUSTOM", False, id="case-at-capacity"
        ),
    ],
)
def test_cuda_prefill_cache_allocation(
    batch_sizes: tuple[int, ...],
    max_num_seqs: int,
    active_limit: int | None,
    prefill_enabled: bool,
    mode: CUDAGraphMode,
    backend: str | None,
    extensible: bool,
) -> None:
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(enable_extensible_kv_cache=True),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=mode),
        model_config=SimpleNamespace(enforce_eager=False),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs, max_num_active_seqs=active_limit
        ),
    )
    GRConfig(
        beam_max_width=128,
        attention_backend=GRAttentionBackend(backend) if backend is not None else None,
        deployment=DeploymentOptions(
            beam_batch_sizes=batch_sizes,
            prefill_graph_enabled=prefill_enabled,
        ),
    ).write_to_vllm_config(config)

    cuda.check_and_update_gr_config(config)

    assert config.cache_config.enable_extensible_kv_cache is extensible


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("mode", "backend", "beam_max_width", "attention", "preset", "expected"),
    [
        pytest.param(
            CompilationMode.VLLM_COMPILE, "inductor", 128, "CUSTOM", {}, False, id="vllm-compile"
        ),
        pytest.param(
            CompilationMode.STOCK_TORCH_COMPILE,
            "inductor",
            128,
            "CUSTOM",
            {},
            False,
            id="stock-compile",
        ),
        pytest.param(
            CompilationMode.VLLM_COMPILE,
            "inductor",
            128,
            "CUSTOM",
            {"dynamic_scale_rblock": True},
            True,
            id="explicit-native-wins",
        ),
        pytest.param(
            CompilationMode.VLLM_COMPILE, "inductor", None, "CUSTOM", {}, None, id="no-beam-width"
        ),
        pytest.param(
            CompilationMode.VLLM_COMPILE, "eager", 128, "CUSTOM", {}, None, id="non-inductor"
        ),
        pytest.param(
            CompilationMode.NONE, "inductor", 128, "CUSTOM", {}, None, id="no-compilation"
        ),
    ],
)
def test_cuda_beam_compile_reduction_order(
    mode: CompilationMode,
    backend: str,
    beam_max_width: int | None,
    attention: str,
    preset: dict[str, bool],
    expected: bool | None,
) -> None:
    """Pin the Inductor reduction order only when Beam compilation will run.

    Inductor consumes ``inductor_compile_config`` for every compiling mode, so
    ``CompilationMode.NONE`` leaves it untouched; an explicit native value wins
    over the GR default and non-Inductor backends stay untouched.
    """
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(enable_extensible_kv_cache=True),
        compilation_config=SimpleNamespace(
            mode=mode,
            cudagraph_mode=CUDAGraphMode.NONE,
            backend=backend,
            inductor_compile_config=dict(preset),
        ),
        model_config=SimpleNamespace(enforce_eager=True, dtype=torch.float16),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_active_seqs=None),
    )
    GRConfig(
        beam_max_width=beam_max_width,
        attention_backend=GRAttentionBackend(attention),
        deployment=DeploymentOptions(beam_batch_sizes=(4,), prefill_graph_enabled=True),
    ).write_to_vllm_config(config)

    cuda.check_and_update_gr_config(config)

    compile_config = config.compilation_config.inductor_compile_config
    if expected is None:
        assert "dynamic_scale_rblock" not in compile_config
    else:
        assert compile_config["dynamic_scale_rblock"] is expected


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize(  # type: ignore[misc]
    ("model_type", "dtype", "table", "quantization", "mode", "eligible"),
    [
        ("qwen3", torch.bfloat16, True, None, CompilationMode.VLLM_COMPILE, True),
        ("qwen3", torch.bfloat16, False, None, CompilationMode.VLLM_COMPILE, True),
        ("qwen3", torch.float16, True, None, CompilationMode.VLLM_COMPILE, False),
        ("qwen3", torch.float16, False, None, CompilationMode.VLLM_COMPILE, False),
        ("qwen3", torch.bfloat16, True, "fp8", CompilationMode.VLLM_COMPILE, False),
        ("qwen3", torch.bfloat16, False, "fp8", CompilationMode.VLLM_COMPILE, False),
        ("llama", torch.bfloat16, True, None, CompilationMode.VLLM_COMPILE, False),
        ("llama", torch.bfloat16, False, None, CompilationMode.VLLM_COMPILE, False),
        ("qwen3", torch.bfloat16, False, None, CompilationMode.NONE, False),
    ],
)
@pytest.mark.parametrize("explicit_precision", [False, True])  # type: ignore[misc]
def test_cuda_qwen3_beam_precision_defaults(
    model_type: str,
    dtype: torch.dtype,
    table: bool,
    quantization: str | None,
    mode: CompilationMode,
    eligible: bool,
    explicit_precision: bool,
) -> None:
    casts = "emulate_precision_casts"
    persistent = "triton.persistent_reductions"
    options = {"combo_kernels": True}
    hf_config = SimpleNamespace()
    if explicit_precision:
        options[casts] = False
        options[persistent] = True
        hf_config.head_dtype = "model"
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(enable_extensible_kv_cache=False),
        compilation_config=SimpleNamespace(
            mode=mode,
            cudagraph_mode=CUDAGraphMode.FULL,
            backend="inductor",
            inductor_compile_config=options,
        ),
        model_config=SimpleNamespace(
            dtype=dtype,
            hf_config=hf_config,
            hf_text_config=SimpleNamespace(model_type=model_type),
            enforce_eager=False,
            quantization=quantization,
        ),
    )
    GRConfig(
        beam_max_width=128,
        attention_backend=GRAttentionBackend.CUSTOM,
        constraint=table_constraint() if table else None,
    ).write_to_vllm_config(config)

    cuda.check_and_update_gr_config(config)

    if explicit_precision:
        assert options[casts] is False
        assert options[persistent] is True
        assert hf_config.head_dtype == "model"
    elif eligible and table:
        assert options[casts] is True
        assert persistent not in options
        assert hf_config.head_dtype == "float32"
    else:
        assert casts not in options
        if eligible:
            assert options[persistent] is False
        else:
            assert persistent not in options
        assert not hasattr(hf_config, "head_dtype")
    assert options["combo_kernels"] is True


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.cpu_test  # type: ignore[misc]
@pytest.mark.parametrize(
    ("explicit", "hybrid", "expected"),
    [
        (False, False, 128),
        (True, False, 64),
        (False, True, 64),
    ],
)  # type: ignore[misc]
def test_ascend_default_kv_block_size(explicit: bool, hybrid: bool, expected: int) -> None:
    config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(block_size=64, user_specified_block_size=explicit),
        model_config=SimpleNamespace(is_hybrid=hybrid),
    )
    with mock.patch("vllm_gr.platforms.ascend.config_compat.apply_engine_core_config_sanitizer"):
        npu.check_and_update_gr_config(config)
    assert config.cache_config.block_size == expected


def test_npu_runtime_patches_preserve_order_and_sum_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_gr.platforms.ascend import config_compat, spawn_patch

    events = []

    def spawn() -> bool:
        events.append("spawn")
        return True

    monkeypatch.setattr(spawn_patch, "apply_npu_spawn_patch", spawn)
    monkeypatch.setattr(
        config_compat, "apply_engine_core_config_sanitizer", lambda cls: events.append("sanitize")
    )
    assert npu.prepare_gr_engine() == 1
    assert events == ["spawn", "sanitize"]


def test_cuda_environment_check_validates_platform_and_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.platforms as platforms

    from tests.helpers.native_platform import native_platform
    from vllm_gr.platforms import compat

    monkeypatch.setattr(platforms, "current_platform", native_platform("CUDA", "cuda"))

    report = {"vllm": "0.30.0"}
    check_versions = mock.Mock(return_value=report)
    monkeypatch.setattr(compat, "check_vllm_runtime", check_versions)

    assert cuda.check_environment() == {
        "vllm": "0.30.0",
        "platform": "cuda",
    }
    check_versions.assert_called_once_with()

    monkeypatch.setattr(platforms, "current_platform", native_platform("ROCM", "cuda"))
    with pytest.raises(RuntimeError, match="requires the native CUDA platform"):
        cuda.check_environment()


pytestmark = pytest.mark.cpu_test
