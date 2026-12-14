# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Exercise native startup-plan hashing and persistence with resolved Ascend geometry."""

import json
import sys
from collections.abc import Callable
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen2Config
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.config.device import DeviceConfig
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.worker import startup_plan

from vllm_gr.config import GRConfig
from vllm_gr.config.models import DeploymentOptions
from vllm_gr.config.parser import ASCEND_KV_PLAN_KEY
from vllm_gr.v1.beam.admission import beam_execution_batch_limit

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]
GIB = 1 << 30


class NativeWorker:
    """Keep the vendor's read and write boundaries and model its budget conversion."""

    def __init__(self, config: VllmConfig) -> None:
        self.vllm_config = config
        self.cache_config = config.cache_config
        self.parallel_config = config.parallel_config
        self.rank = 0
        self.init_snapshot = SimpleNamespace(free_memory=63 * GIB)
        self.model_runner = SimpleNamespace(model_memory_usage=256)
        self.reads: list[tuple[object, int]] = []
        self.writes: list[tuple[object, int]] = []
        self.physical_bytes = 50 * GIB

    def determine_available_memory(self) -> int:
        self.reads.append(
            (
                deepcopy(self.vllm_config.additional_config.get(ASCEND_KV_PLAN_KEY)),
                self.model_runner.model_memory_usage,
            )
        )
        startup_plan.maybe_apply_startup_plan(self)
        physical = cast(int | None, self.cache_config.kv_cache_memory_bytes)
        return 336 if physical is None else physical // 2

    def compile_or_warm_up_model(self) -> None:
        self.writes.append(
            (
                deepcopy(self.vllm_config.additional_config.get(ASCEND_KV_PLAN_KEY)),
                self.model_runner.model_memory_usage,
            )
        )
        if self.cache_config.kv_cache_memory_bytes is None:
            startup_plan.maybe_save_startup_plan(self, self.physical_bytes)


@pytest.fixture  # type: ignore[misc]
def ascend_modules(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    vendor_worker = ModuleType("vllm_ascend.worker.worker")
    vars(vendor_worker)["NPUWorker"] = NativeWorker
    vendor_attention = ModuleType("vllm_ascend.attention.attention_v1")
    vars(vendor_attention).update(AscendAttentionBackend=object, AscendAttentionBackendImpl=object)
    worker = "vllm_gr.v1.worker.npu.worker"
    runtime = "vllm_gr.v1.worker.npu.v2.execution"
    graph = "vllm_gr.v1.worker.npu.v2.acl_graph"
    names = (worker, runtime, graph, "vllm_gr.v1.attention.backends.ascend_v2")
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, vendor_worker.__name__, vendor_worker)
        imports.setitem(sys.modules, vendor_attention.__name__, vendor_attention)
        for name in names:
            imports.delitem(sys.modules, name, raising=False)
            package, _, child = name.rpartition(".")
            if parent := sys.modules.get(package):
                imports.delattr(parent, child, raising=False)
        try:
            return import_module(worker), import_module(runtime), import_module(graph)
        finally:
            # Keep native vLLM and Torch imports alive. Reimporting them can
            # re-register process-global compiler artifacts.
            for name in names:
                sys.modules.pop(name, None)
                package, _, child = name.rpartition(".")
                if parent := sys.modules.get(package):
                    vars(parent).pop(child, None)


@pytest.fixture  # type: ignore[misc]
def boots(
    ascend_modules: tuple[Any, Any, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Any:
    worker, runtime, graphs = ascend_modules
    monkeypatch.setattr("vllm_gr.platforms.install_gr_platform_on_worker", lambda _: None)
    monkeypatch.setattr(
        "vllm_gr.platforms.ascend.config_compat.install_ascend_config_filter", lambda: None
    )
    monkeypatch.setattr(startup_plan.envs, "VLLM_ENABLE_STARTUP_PLAN", True)
    monkeypatch.setattr(startup_plan.envs, "VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(
        startup_plan,
        "current_platform",
        SimpleNamespace(
            get_device_name=lambda: "Ascend 910B1",
            get_device_total_memory=lambda: 64 * GIB,
            get_device_capability=lambda: None,
        ),
    )
    fingerprints: list[str] = []
    reads: list[str] = []
    fingerprint: Callable[..., str] = startup_plan.compute_plan_fingerprint
    load_plan: Callable[[str], dict[str, Any] | None] = startup_plan._load_plan

    def record_fingerprint(*args: Any) -> str:
        value = fingerprint(*args)
        fingerprints.append(value)
        return value

    def record_read(value: str) -> dict[str, Any] | None:
        reads.append(value)
        return load_plan(value)

    monkeypatch.setattr(startup_plan, "compute_plan_fingerprint", record_fingerprint)
    monkeypatch.setattr(startup_plan, "_load_plan", record_read)
    model_dir = tmp_path / "model"
    Qwen2Config(
        architectures=["Qwen2ForCausalLM"],
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=1,
        intermediate_size=64,
    ).save_pretrained(model_dir)
    model = ModelConfig(
        model=str(model_dir), max_model_len=256, dtype="float16", skip_tokenizer_init=True
    )
    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=1, dtype=torch.float16)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(empty_cache=lambda: None, mem_get_info=lambda _: (0, 0)),
        raising=False,
    )

    def create(
        *,
        ratio: float = 0.90,
        requested: float | None = None,
        active: int = 2,
        batches: tuple[int, ...] = (1, 2),
        eager: bool = False,
        prefill: bool = True,
        full: bool = False,
        eligible_piecewise: bool | None = None,
        bsnd: str = "",
        widths: tuple[int, ...] = (),
        extra_reserved: int = 0,
        historical: bool = False,
        groups: tuple[tuple[int, ...], ...] | None = None,
        max_length: int = 256,
        buckets: tuple[int, ...] = (128, 512),
    ) -> Any:
        config = VllmConfig(device_config=DeviceConfig(device="cpu"))
        config.model_config = deepcopy(model)
        config.model_config.max_model_len = max_length
        config.model_config.enforce_eager = eager
        config.cache_config = CacheConfig(block_size=128, gpu_memory_utilization=ratio)
        config.scheduler_config = SchedulerConfig.default_factory(
            max_model_len=max_length,
            max_num_batched_tokens=512,
            max_num_seqs=8,
            max_num_active_seqs=active,
        )
        if eligible_piecewise is None:
            config.compilation_config = CompilationConfig(cudagraph_mode=CUDAGraphMode.NONE)
        else:
            config.compilation_config = CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                cudagraph_mode=CUDAGraphMode.PIECEWISE,
                cudagraph_capture_sizes=[8],
                splitting_ops=list(CompilationConfig._attention_ops),
            )
            from vllm_gr.ops import sliced_logits

            monkeypatch.setattr(sliced_logits, "uses_direct_qwen_logits", lambda value: value)
        gr = GRConfig(
            beam_max_width=8,
            beam_max_decode_steps=3,
            beam_graph_enabled=full,
            beam_graph_batch_size=1,
            npu_decode_execution="xllm",
            deployment=DeploymentOptions(
                beam_batch_sizes=batches,
                prefill_graph_enabled=prefill,
                prefill_token_buckets=buckets,
            ),
        )
        gr.write_to_vllm_config(config)
        instance = worker.AscendGRWorker(config)
        instance.requested_memory = 64 * GIB * ratio if requested is None else requested
        native = instance.model_runner
        native.vllm_config = config
        native.device = torch.device("cpu")
        native.get_model = lambda: eligible_piecewise
        native.get_kv_cache_spec = lambda: {"layer": spec}
        config.compilation_config.static_forward_context["layer"] = SimpleNamespace(kv_cache=None)
        beam = runtime.AscendBeamRuntime(native, gr)
        native._gr_ascend_beam = beam
        beam.beam_workspace = SimpleNamespace(
            max_batch_size=beam_execution_batch_limit(config.scheduler_config),
            memory_bytes=96 + extra_reserved,
        )
        beam.beam_execution = SimpleNamespace(
            stage_memory_bytes=lambda: 0, suffix_memory_bytes=lambda _: 0
        )
        beam.warmup_beam_advance = lambda: None
        beam.synchronize = lambda: None

        def make_graph() -> Any:
            return graphs.AscendGraphManager(
                beam, gr, {"decode_graph_widths": widths, "bsnd_capture_specs": bsnd}
            )

        if eager:
            return instance
        if historical:
            with patch(
                "vllm_gr.v1.worker.prefill_graph_common.get_default_buckets",
                return_value=[128, 256],
            ):
                graph = make_graph()
        else:
            graph = make_graph()
        beam.graph_manager = graph
        if groups is not None:
            # Test-only resolved geometry. These cases retain the same largest bucket.
            graph.buckets = tuple(sorted(token for group in groups for token in group))
            assert max(graph.buckets) == 512
            graph.tnd_workspace_groups = groups

        def capture() -> None:
            assert beam.kv_cache is not None
            assert graph._profile_cache_restore is not None

        graph._capture_graphs = capture
        return instance

    return SimpleNamespace(
        new=create,
        fingerprints=fingerprints,
        reads=reads,
        graph_module=graphs,
        spec=spec,
    )


def beam_of(worker: Any) -> Any:
    return worker.model_runner._gr_ascend_beam


def snapshot_of(worker: Any) -> Any:
    return worker.vllm_config.additional_config[ASCEND_KV_PLAN_KEY]


def cold(worker: Any) -> None:
    assert worker.determine_available_memory() == 336
    assert worker.cache_config.kv_cache_memory_bytes is None
    graph = beam_of(worker).graph_manager
    assert graph is None or graph.profile_capture_count == int(graph._has_capture_shapes())
    worker.compile_or_warm_up_model()
    assert worker.reads == worker.writes
    assert worker.reads[0][1] == 256 + snapshot_of(worker)["reserved_bytes"]


def warm(worker: Any, physical: int = 50 * GIB) -> None:
    assert worker.determine_available_memory() == physical // 2
    assert worker.determine_available_memory() == physical // 2
    assert worker.cache_config.kv_cache_memory_bytes == physical
    assert len(worker.reads) == 1
    graph = beam_of(worker).graph_manager
    assert graph is None or graph.profile_capture_count == 0


def test_equivalent_plan_ignores_runtime_state(boots: Any, tmp_path: Path) -> None:
    first = boots.new()
    cold(first)
    snapshot = snapshot_of(first)
    graph = beam_of(first).graph_manager
    assert snapshot["graph"]["tnd_workspace_groups"] == [[512, 256, 128]]
    assert snapshot["graph"]["extra_blocks"] == 6
    assert snapshot["reserved_bytes"] == 96 + 6 * boots.spec.page_size_bytes
    assert boots.fingerprints[0] == boots.fingerprints[1]
    (path,) = (tmp_path / "startup_plan").glob("startup_plan_*.json")
    assert json.loads(path.read_text())["kv_cache_memory_bytes"] == 50 * GIB

    graph.captured = True
    graph.pool = object()
    graph.replays["TND"] = 6
    graph.profile_capture_count += 9
    assert graph.startup_plan_factors() == snapshot["graph"]
    graph.tnd_workspace_groups = ((128,),)
    assert snapshot["graph"]["tnd_workspace_groups"] == [[512, 256, 128]]
    warm(boots.new())
    assert boots.reads == [boots.fingerprints[0]] * 2


@pytest.mark.parametrize("version", [6, 7])  # type: ignore[misc]
def test_old_tuple_rejected(boots: Any, version: int) -> None:
    old = boots.new()
    old.vllm_config.additional_config[ASCEND_KV_PLAN_KEY] = (version, 2)
    startup_plan.maybe_save_startup_plan(old, old.physical_bytes)
    startup_plan.maybe_apply_startup_plan(old)
    assert old.cache_config.kv_cache_memory_bytes == old.physical_bytes
    new = boots.new()
    new.vllm_config.additional_config[ASCEND_KV_PLAN_KEY] = (version, 2)
    cold(new)
    assert boots.reads[0] != boots.reads[1]
    warm(boots.new())


@pytest.mark.parametrize(  # type: ignore[misc]
    ("first", "second", "fields"),
    [
        ({"historical": True}, {}, {"tnd_workspace_groups", "extra_blocks"}),
        ({"groups": ((512, 128),)}, {}, {"tnd_workspace_groups"}),
        ({}, {"groups": ((512,), (256, 128))}, {"tnd_workspace_groups"}),
        ({}, {"groups": ((128, 256, 512),)}, {"tnd_workspace_groups"}),
        ({}, {"bsnd": "128,1"}, {"bsnd_specs"}),
        ({"full": True}, {"full": True, "widths": (4,)}, {"decode_shapes"}),
        ({"eligible_piecewise": False}, {"eligible_piecewise": True}, {"piecewise_shape"}),
        ({"batches": (1,)}, {"batches": (1,), "active": 4}, set()),
        ({}, {"extra_reserved": 1}, set()),
    ],
)
def test_resolved_plan_changes_reject_cached_budget(
    boots: Any,
    first: dict[str, Any],
    second: dict[str, Any],
    fields: set[str],
) -> None:
    a, b = boots.new(**first), boots.new(**second)
    assert a.vllm_config.compile_factors() == b.vllm_config.compile_factors()
    cold(a)
    cold(b)
    factors_a, factors_b = snapshot_of(a)["graph"], snapshot_of(b)["graph"]
    assert {key for key in factors_a if factors_a[key] != factors_b[key]} == fields
    assert boots.reads[0] != boots.reads[1]
    warm(boots.new(**second))
    assert boots.reads[1] == boots.reads[2]


@pytest.mark.parametrize("ratios", [(0.90, 0.70), (0.70, 0.90)])  # type: ignore[misc]
def test_requested_memory_bytes_are_hashed(boots: Any, ratios: tuple[float, float]) -> None:
    first, second = (boots.new(ratio=ratio) for ratio in ratios)
    assert first.vllm_config.compile_factors() == second.vllm_config.compile_factors()
    for worker in (first, second):
        if worker.requested_memory < 50 * GIB:
            worker.physical_bytes = 40 * GIB
        cold(worker)
    assert boots.reads[0] != boots.reads[1]
    equal_target = boots.new(ratio=ratios[0], requested=second.requested_memory + 0.1)
    warm(equal_target, physical=second.physical_bytes)


@pytest.mark.parametrize(("prefill", "eager"), [(True, False), (False, False), (False, True)])  # type: ignore[misc]
def test_accounting_policy_only_affects_capture_plans(
    boots: Any,
    monkeypatch: pytest.MonkeyPatch,
    prefill: bool,
    eager: bool,
) -> None:
    before = boots.new(prefill=prefill, eager=eager)
    cold(before)
    monkeypatch.setattr(boots.graph_module, "_GRAPH_ACCOUNTING_POLICY", "another-policy")
    after = boots.new(prefill=prefill, eager=eager)
    if prefill:
        cold(after)
        assert boots.reads[0] != boots.reads[1]
    else:
        warm(after)
        assert boots.reads[0] == boots.reads[1]
        factors = snapshot_of(after)["graph"]
        if eager:
            assert factors is None
        else:
            assert factors["accounting_policy"] is None
            assert factors["tnd_workspace_groups"] == factors["decode_shapes"] == []


def test_explicit_budget_uses_native_conversion_without_disk_lookup(boots: Any) -> None:
    worker = boots.new()
    worker.cache_config.kv_cache_memory_bytes = 1024
    assert worker.determine_available_memory() == 512
    worker.compile_or_warm_up_model()
    assert beam_of(worker).graph_manager.profile_capture_count == 0
    assert beam_of(worker).kv_budget_source == "explicit"
    assert ASCEND_KV_PLAN_KEY not in worker.vllm_config.additional_config
    assert boots.reads == boots.fingerprints == []
    assert worker.reads == worker.writes == [(None, 256)]


def test_free_memory_gate_and_model_length_drift(boots: Any) -> None:
    first = boots.new()
    cold(first)
    warm(boots.new())
    low = boots.new()
    low.init_snapshot.free_memory -= 1
    assert low.determine_available_memory() == 336
    assert low.cache_config.kv_cache_memory_bytes is None
    assert beam_of(low).graph_manager.profile_capture_count == 1
    assert len(set(boots.reads)) == 1

    changed = boots.new(active=1)
    assert changed.determine_available_memory() == 336
    lookup = boots.reads[-1]
    changed.vllm_config.model_config.max_model_len = 128
    changed.compile_or_warm_up_model()
    assert boots.fingerprints[-1] != lookup
    assert changed.reads == changed.writes
    retry = boots.new(active=1)
    assert retry.determine_available_memory() == 336
    assert boots.reads[-1] == lookup


@pytest.mark.parametrize(("length", "cols", "extra"), [(127, 1, 2), (128, 1, 2), (129, 2, 3)])  # type: ignore[misc]
def test_ascend_block_boundary(boots: Any, length: int, cols: int, extra: int) -> None:
    worker = boots.new(max_length=length, batches=(1,), buckets=(length,))
    graph = beam_of(worker).graph_manager
    assert (graph.cols, graph.extra_blocks) == (cols, extra)
    assert graph.reserved_bytes({"layer": boots.spec}) == extra * boots.spec.page_size_bytes
    assert beam_of(boots.new(prefill=False)).graph_manager.extra_blocks == 0


@pytest.mark.parametrize("size", [128, 64])  # type: ignore[misc]
def test_beam_layout_validation(size: int) -> None:
    from vllm_gr.v1.worker.npu.v2.kv_cache import _beam_spec

    spec = FullAttentionSpec(block_size=size, num_kv_heads=1, head_size=1, dtype=torch.float16)
    config = KVCacheConfig(0, [], [KVCacheGroupSpec(["layer"], spec)])
    if size == 128:
        assert _beam_spec(config) is spec
    else:
        with pytest.raises(ValueError, match="128-token"):
            _beam_spec(config)


def test_prefill_capture_uses_group_order_and_workspace_lifetime(boots: Any) -> None:
    worker = boots.new(groups=((512,), (256, 128)), bsnd="128,1")
    graph = beam_of(worker).graph_manager
    calls: list[tuple[Any, ...]] = []

    def capture(layout: str, tokens: int, batch: int, *, shared_workspaces: Any = None) -> None:
        calls.append((layout, tokens, batch, shared_workspaces))

    graph._capture_prefill = capture
    for _ in range(2):
        graph._capture_prefill_graphs()
    assert [call[:3] for call in calls] == [
        ("BSND", 128, 1),
        ("TND", 512, 2),
        ("TND", 256, 2),
        ("TND", 128, 2),
    ] * 2
    for offset in (0, 4):
        assert calls[offset][3] is None
        assert calls[offset + 1][3] is not calls[offset + 2][3]
        assert calls[offset + 2][3] is calls[offset + 3][3]
    assert calls[1][3] is not calls[5][3]
    assert calls[2][3] is not calls[6][3]
