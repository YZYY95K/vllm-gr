# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Verify the official NPU Worker retains ownership of device initialization."""

import subprocess
import sys

import pytest

from tests.helpers.paths import REPO_ROOT

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_ascend_subclass_preserves_initialization_order_and_native_class() -> None:
    code = """
import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

events = []
decisions = []
class NativeWorker:
    def __init__(self):
        events.append("native_init")
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_active_seqs=1),
            additional_config={},
        )
        self.cache_config = SimpleNamespace(kv_cache_memory_bytes=None)
        self.requested_memory = 1024
        self.hit = None
        self.memory_error = None
        self.warmup_error = None
        self.snapshots = []
    def load_model(self):
        self.model_runner._gr_ascend_beam.kv_budget_source = "unknown"
        self.model_runner._gr_ascend_beam.beam_workspace = object()
    def init_device(self):
        events.append("native_device")
        events.append("native_workspace")
        self.model_runner = self._make_model_runner()
    def _make_model_runner(self):
        events.append("native_runner")
        return SimpleNamespace(vllm_config=self.vllm_config, model_memory_usage=256)
    def determine_available_memory(self):
        events.append("native_memory")
        self.snapshots.append(self.vllm_config.additional_config.get(plan_key))
        if self.hit is not None:
            self.cache_config.kv_cache_memory_bytes = self.hit
        if self.memory_error:
            raise self.memory_error
        if self.cache_config.kv_cache_memory_bytes is not None:
            return self.cache_config.kv_cache_memory_bytes
        return (1024 - self.model_runner.model_memory_usage) // 2
    def compile_or_warm_up_model(self):
        events.append("native_warmup")
        self.snapshots.append(self.vllm_config.additional_config.get(plan_key))
        if self.warmup_error:
            raise self.warmup_error
        return self.model_runner.model_memory_usage

native = ModuleType("vllm_ascend.worker.worker")
native.NPUWorker = NativeWorker
sys.modules[native.__name__] = native
vllm = ModuleType("vllm")
vllm.envs = SimpleNamespace(VLLM_ENABLE_STARTUP_PLAN=True)
sys.modules["vllm"] = vllm
logger = ModuleType("vllm.logger")
def init_logger(name):
    if name != "vllm.vllm_gr.v1.worker.npu.worker":
        return SimpleNamespace(info=lambda *args: None)
    return SimpleNamespace(info=lambda *args: decisions.append(args))
logger.init_logger = init_logger
sys.modules[logger.__name__] = logger
hot_update = ModuleType("vllm_gr.v1.worker.hot_update")
hot_update.reload_trie = None
sys.modules[hot_update.__name__] = hot_update
readiness = ModuleType("vllm_gr.v1.engine.worker_readiness")
readiness.worker_backend_readiness = lambda worker: worker.model_runner
sys.modules[readiness.__name__] = readiness
fake_runner = ModuleType("vllm_gr.v1.worker.npu.v2.runner")
def bind_runner(runner, config):
    events.append("gr_bind")
    graph = SimpleNamespace(profile_capture_count=0)
    runtime = SimpleNamespace(
        gr=config, beam_execution=object(), beam_workspace=None, graph_manager=graph,
        kv_cache=None, kv_budget_source="unknown", profile_result=176,
        reserved_memory_bytes=lambda: 96 if config.beam_max_width is not None else 0,
        startup_plan_factors=lambda reserved: {
            "beam_batch_limit": runner.vllm_config.scheduler_config.max_num_active_seqs,
            "reserved_bytes": reserved,
        },
        warmup_beam_advance=lambda: events.append("gr_beam_warmup"),
    )
    def profile_graphs():
        events.append("graph_profile")
        graph.profile_capture_count += 1
        if isinstance(runtime.profile_result, Exception):
            raise runtime.profile_result
        return runtime.profile_result
    runtime.profile_graph_memory = profile_graphs
    runner._gr_ascend_beam = runtime
    return runner
fake_runner.bind_beam_runner = bind_runner
sys.modules[fake_runner.__name__] = fake_runner
worker_module = importlib.import_module("vllm_gr.v1.worker.npu.worker")
plan_key = worker_module.ASCEND_KV_PLAN_KEY
beam = SimpleNamespace(beam_max_width=32, attention_backend=None)
ordinary = SimpleNamespace(beam_max_width=None, attention_backend=None)
with patch("vllm_gr.platforms.ascend.config_compat.install_ascend_config_filter",
           side_effect=lambda: events.append("filter")), \\
     patch("vllm_gr.platforms.install_gr_platform_on_worker",
           side_effect=lambda cfg: events.append("install_platform")), \\
     patch.object(worker_module.GRConfig, "from_vllm_config", return_value=beam) as config:
    worker = worker_module.AscendGRWorker()
    worker.init_device()
    assert worker.get_gr_worker_readiness() is worker.model_runner
    assert type(worker).init_device is NativeWorker.init_device
    assert worker.model_runner.vllm_config is worker.vllm_config
    assert plan_key not in worker.vllm_config.additional_config
    def raises(fn, message):
        try:
            fn()
        except RuntimeError as error:
            assert message in str(error), error
        else:
            raise AssertionError(f"Expected {message}")
    raises(worker.determine_available_memory, "must be initialized")
    worker.load_model()
    assert worker.determine_available_memory() == 160
    assert worker.determine_available_memory() == 160
    assert worker.available_kv_cache_memory_bytes == 160
    assert worker.model_runner.model_memory_usage == 256
    assert worker.compile_or_warm_up_model() == 352
    assert worker.model_runner.model_memory_usage == 256
    snapshot = worker.vllm_config.additional_config[plan_key]
    assert worker.snapshots == [snapshot, snapshot]
    assert snapshot == {
        "beam_batch_limit": 1, "reserved_bytes": 96, "requested_memory_bytes": 1024,
    }
    assert events == [
        "filter", "native_init", "install_platform", "native_device", "native_workspace",
        "native_runner", "gr_bind", "native_memory", "graph_profile", "native_warmup",
        "gr_beam_warmup",
    ], events
    assert [args[1:3] for args in decisions] == [("automatic", 1)]

    def new_worker():
        candidate = worker_module.AscendGRWorker()
        candidate.init_device()
        if hasattr(candidate.model_runner, "_gr_ascend_beam"):
            candidate.load_model()
        return candidate

    explicit = new_worker()
    explicit.cache_config.kv_cache_memory_bytes = 1024
    assert explicit.determine_available_memory() == 1024
    assert explicit.compile_or_warm_up_model() == 256
    assert plan_key not in explicit.vllm_config.additional_config
    hit = new_worker()
    hit.hit = 600
    assert hit.determine_available_memory() == hit.determine_available_memory() == 600
    assert len(hit.snapshots) == 1
    assert hit.compile_or_warm_up_model() == 256
    assert [args[1:3] for args in decisions] == [
        ("automatic", 1), ("explicit", 0), ("startup_plan", 0),
    ]
    hit.load_model()
    assert hit.cache_config.kv_cache_memory_bytes is None
    assert plan_key not in hit.vllm_config.additional_config
    hit.hit = None
    assert hit.determine_available_memory() == 160

    with patch.object(vllm.envs, "VLLM_ENABLE_STARTUP_PLAN", False):
        disabled = new_worker()
        disabled.model_runner._gr_ascend_beam.profile_result = 0
        assert disabled.determine_available_memory() == 336
        assert plan_key not in disabled.vllm_config.additional_config
        assert decisions[-1][1:3] == ("automatic", 1)

    for stage in ("native memory", "graph probe", "insufficient"):
        failed = new_worker()
        count = len(decisions)
        if stage == "native memory":
            failed.hit = 600
            failed.memory_error = RuntimeError(stage)
            message = stage
        elif stage == "graph probe":
            failed.model_runner._gr_ascend_beam.profile_result = RuntimeError(stage)
            message = stage
        else:
            failed.model_runner._gr_ascend_beam.profile_result = 336
            message = "Insufficient NPU memory"
        raises(failed.determine_available_memory, message)
        workspace = failed.model_runner._gr_ascend_beam.beam_workspace
        raises(failed.load_model, "recreate the worker before retrying")
        raises(failed.determine_available_memory, "recreate the worker before retrying")
        assert failed.model_runner._gr_ascend_beam.beam_workspace is workspace
        assert failed.cache_config.kv_cache_memory_bytes is None
        assert failed.model_runner.model_memory_usage == 256
        assert len(decisions) == count
    assert new_worker().determine_available_memory() == 160

    worker.warmup_error = RuntimeError("native warmup")
    count = len(decisions)
    raises(worker.compile_or_warm_up_model, "native warmup")
    assert worker.model_runner.model_memory_usage == 256
    assert len(decisions) == count

    for backend in (None, worker_module.GRAttentionBackend.CUSTOM):
        ordinary.attention_backend = backend
        config.return_value = ordinary
        standard = new_worker()
        assert hasattr(standard.model_runner, "_gr_ascend_beam") is (backend is not None)
        assert standard.determine_available_memory() == 384
        assert plan_key not in standard.vllm_config.additional_config
        assert len(decisions) == count
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_ascend_v2_kv_policy_requests_contiguous_pages_for_beam_only() -> None:
    code = """
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

class FullAttentionSpec:
    page_size_bytes = real_page_size_bytes = 128

class AscendBeamAttentionImpl:
    pass

vendor_calls = []
def native(layer, config, spec):
    vendor_calls.append((layer, config, spec))
    return layer.native_result

modules = {
    "torch": {},
    "vllm.v1.kv_cache_interface": {"FullAttentionSpec": FullAttentionSpec},
    "vllm_gr.v1.attention.backends.ascend_v2": {
        "AscendBeamAttentionImpl": AscendBeamAttentionImpl,
    },
    "vllm_ascend.worker.v2": {
        "attn_utils": SimpleNamespace(requires_contiguous_pa_kv_cache=native),
    },
}
for name, fields in modules.items():
    module = ModuleType(name)
    vars(module).update(fields)
    sys.modules[name] = module

from vllm_ascend.worker.v2 import attn_utils
from vllm_gr.config import GRConfig
from vllm_gr.v1.worker.npu.v2.kv_cache import install_beam_kv_allocation_policy

layer = SimpleNamespace(impl=AscendBeamAttentionImpl(), native_result=False)
config = SimpleNamespace(beam_max_width=32)
spec = FullAttentionSpec()
with patch.object(GRConfig, "from_vllm_config", side_effect=lambda cfg: cfg):
    install_beam_kv_allocation_policy()
    patched = attn_utils.requires_contiguous_pa_kv_cache
    install_beam_kv_allocation_policy()
    assert attn_utils.requires_contiguous_pa_kv_cache is patched
    assert patched(layer, config, spec) is True
    assert vendor_calls == []
    spec.page_size_bytes *= 2
    assert patched(layer, config, spec) is False
    spec.page_size_bytes = spec.real_page_size_bytes
    config.beam_max_width = None
    assert patched(layer, config, spec) is False
    layer = SimpleNamespace(impl=object(), native_result=True)
    config.beam_max_width = 32
    assert patched(layer, config, spec) is True
    assert len(vendor_calls) == 3
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
