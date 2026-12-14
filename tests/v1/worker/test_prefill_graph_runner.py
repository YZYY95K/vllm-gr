# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Unit tests for BeamPrefillGraphRunner."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.helpers.gr_config import engine_config
from vllm_gr.v1.worker import prefill_graph_common


class StubPrefillRunner(prefill_graph_common.BasePrefillGraphRunner):  # type: ignore[misc]
    pass


class MockModelRunner:
    def __init__(self, **options: Any) -> None:
        self.device = torch.device("cpu")
        self.vllm_config: Any = engine_config(**options)


def test_match_bucket_standard() -> None:
    runner = MockModelRunner()
    graph_runner = StubPrefillRunner(runner, buckets=[512, 1024, 2048, 4096])

    # Requests use the smallest captured bucket that can hold them.
    assert graph_runner.match_bucket(400) == 512
    assert graph_runner.match_bucket(750) == 1024
    assert graph_runner.match_bucket(2000) == 2048
    assert graph_runner.match_bucket(4097) is None


def test_match_bucket_dense_default_range() -> None:
    graph_runner = StubPrefillRunner(MockModelRunner())

    # Without the bound override the grid is the plain step range: every total
    # maps to the same bucket it did before the small buckets existed, so a
    # 128-token or 17-token cache hit still replays in the graph it used to.
    assert graph_runner.match_bucket(1) == 128
    assert graph_runner.match_bucket(16) == 128
    assert graph_runner.match_bucket(17) == 128
    assert graph_runner.match_bucket(128) == 128
    assert graph_runner.match_bucket(129) == 256
    assert graph_runner.match_bucket(8192) == 8192
    assert graph_runner.match_bucket(8193) is None


def test_match_bucket_small_buckets_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    graph_runner = StubPrefillRunner(MockModelRunner(prefill_kv_bound=1024))

    # With the override set, an exact small bucket serves the cache-hit tails:
    # tail 1 (a separate gemv shape) gets bucket 1, tails 2..16 get bucket 16,
    # and everything above keeps the step range.
    assert graph_runner.match_bucket(1) == 1
    assert graph_runner.match_bucket(16) == 16
    assert graph_runner.match_bucket(17) == 128
    assert graph_runner.match_bucket(128) == 128
    assert graph_runner.match_bucket(129) == 256


def test_get_prefill_logit_indices() -> None:
    runner = MockModelRunner()
    graph_runner = StubPrefillRunner(runner)
    indices = graph_runner.get_prefill_logit_indices([200, 300])
    # 200 tokens -> end at index 199; + 300 tokens -> end at index 499
    assert indices == [199, 499]


def test_is_prefill_phase_batch() -> None:
    from types import SimpleNamespace

    import numpy as np

    from vllm_gr.v1.worker.prefill_graph_runner import is_prefill_phase_batch

    def make_batch(
        computed: list[int], prompt: list[int], **extra: Any
    ) -> tuple[SimpleNamespace, SimpleNamespace]:
        req_ids = [f"r{i}" for i in range(len(computed))]
        input_batch = SimpleNamespace(
            num_computed_tokens_cpu=np.array(computed),
            num_prompt_tokens=np.array(prompt),
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        )
        runner = SimpleNamespace(input_batch=input_batch)
        fields = {
            "beam_data": {},
            "scheduled_spec_decode_tokens": {},
            "scheduled_encoder_inputs": {},
            "num_scheduled_tokens": {req_id: 1 for req_id in req_ids},
        }
        fields.update(extra)
        return runner, SimpleNamespace(**fields)

    # First chunks (num_computed == 0 < num_prompt) -> True.
    runner, output = make_batch([0, 0], [128, 64])
    assert is_prefill_phase_batch(runner, output) is True

    # Cached / chunked prefill continuations -> True (cached prefill supported).
    runner, output = make_batch([30, 32], [128, 64])
    assert is_prefill_phase_batch(runner, output) is True

    # Ordinary decode mixed in (num_computed == num_prompt) -> False.
    runner, output = make_batch([128, 32], [128, 64])
    assert is_prefill_phase_batch(runner, output) is False

    # Beam decode -> False.
    runner, output = make_batch([0, 0], [128, 64], beam_data={"r1": {"is_beam_decode": True}})
    assert is_prefill_phase_batch(runner, output) is False

    # Spec decode / encoder batches -> False.
    runner, output = make_batch([0, 0], [128, 64], scheduled_spec_decode_tokens={"r1": [7]})
    assert is_prefill_phase_batch(runner, output) is False
    runner, output = make_batch([0, 0], [128, 64], scheduled_encoder_inputs={"r1": [0]})
    assert is_prefill_phase_batch(runner, output) is False

    # Empty batch -> False.
    runner, output = make_batch([], [])
    assert is_prefill_phase_batch(runner, output) is False

    # Non-dense row mapping: scheduled requests live on scattered rows, and a
    # stale decode row sits in position 0. Positional indexing would reject
    # this batch; the row mapping admits it (all scheduled rows are prefill).
    scrambled_input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([10, 100, 5]),
        num_prompt_tokens=np.array([20, 100, 10]),
        req_id_to_index={"rA": 2, "rB": 0},
    )
    scrambled_runner = SimpleNamespace(input_batch=scrambled_input_batch)
    scrambled_output = SimpleNamespace(
        beam_data={},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"rA": 1, "rB": 1},
    )
    assert is_prefill_phase_batch(scrambled_runner, scrambled_output) is True

    # The same layout with a decode request scheduled on a non-positional row
    # is correctly rejected (positional indexing would have missed it).
    decode_scrambled_input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([5, 0, 100]),
        num_prompt_tokens=np.array([10, 20, 100]),
        req_id_to_index={"rA": 2, "rB": 1},
    )
    decode_scrambled_runner = SimpleNamespace(input_batch=decode_scrambled_input_batch)
    assert is_prefill_phase_batch(decode_scrambled_runner, scrambled_output) is False

    # A scheduled request missing from the row mapping fails the check.
    missing_row_input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([0]),
        num_prompt_tokens=np.array([10]),
        req_id_to_index={},
    )
    missing_row_runner = SimpleNamespace(input_batch=missing_row_input_batch)
    assert is_prefill_phase_batch(missing_row_runner, scrambled_output) is False

    # Missing input-batch state -> False.
    output = SimpleNamespace(
        beam_data={},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r1": 1},
    )
    assert is_prefill_phase_batch(SimpleNamespace(input_batch=None), output) is False


def test_is_prefill_graph_enabled() -> None:
    from vllm_gr.v1.worker.prefill_graph_runner import is_prefill_graph_enabled

    assert is_prefill_graph_enabled(MockModelRunner())
    assert not is_prefill_graph_enabled(MockModelRunner(prefill_graph_enabled=False))


def test_npu_gates_allow_prefill_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(prefill_graph_common, "is_npu_platform", lambda: True)
    from vllm_gr.v1.worker.prefill_graph_runner import (
        is_prefill_graph_enabled,
        is_prefill_phase_batch,
    )

    assert is_prefill_graph_enabled(MockModelRunner())
    assert not is_prefill_graph_enabled(MockModelRunner(prefill_graph_enabled=False))

    # Prefill-phase batches classify as prefill-phase on NPU.
    import numpy as np

    input_batch = SimpleNamespace(
        num_computed_tokens_cpu=np.array([0]),
        num_prompt_tokens=np.array([128]),
        req_id_to_index={"r1": 0},
    )
    runner = SimpleNamespace(input_batch=input_batch)
    output_std = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r1")],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        beam_data={},
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r1": 1},
    )
    assert is_prefill_phase_batch(runner, output_std) is True


def test_multi_req_graph_buffers() -> None:
    runner = MockModelRunner()
    graph_runner = StubPrefillRunner(runner, buckets=[1024])
    buf = graph_runner.buffers[1024]

    # Initially empty
    assert not graph_runner.has_captured_graph(1024, num_reqs=1)
    assert not graph_runner.has_captured_graph(1024, num_reqs=4)

    # Set mock graphs for 1..8 requests
    for r in range(1, 9):
        buf.captured_graphs[r] = f"mock_graph_{r}"
        buf.output_bufs[r] = torch.zeros(1024)

    for r in range(1, 9):
        assert graph_runner.has_captured_graph(1024, num_reqs=r)
    # > 8 requests not captured
    assert not graph_runner.has_captured_graph(1024, num_reqs=9)


def test_platform_dispatcher(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.helpers.cuda_platform import CudaGRPlatform
    from vllm_gr.platforms.interface import GRPlatform
    from vllm_gr.v1.worker import prefill_graph_runner as dispatcher

    runner = MockModelRunner()
    # CUDA no longer provides a Prefill graph runner through the facade.
    monkeypatch.setattr(dispatcher, "get_current_gr_platform", CudaGRPlatform)
    with pytest.raises(NotImplementedError, match="cuda has no GR prefill graph runner"):
        dispatcher.get_active_v1_prefill_graph_runner_cls()

    vendor = GRPlatform()
    monkeypatch.setattr(dispatcher, "get_current_gr_platform", lambda: vendor)
    with pytest.raises(NotImplementedError, match="unspecified has no GR prefill graph runner"):
        dispatcher.BeamPrefillGraphRunner(runner)

    class VendorRunner:
        def __init__(self, **kwargs: Any) -> None:
            self.model_runner = kwargs["model_runner"]

    monkeypatch.setattr(vendor, "get_v1_prefill_graph_runner_cls", lambda: VendorRunner)
    custom = dispatcher.BeamPrefillGraphRunner(runner)
    assert isinstance(custom, VendorRunner)
    assert custom.model_runner is runner


def test_bucket_clamp_to_max_num_batched_tokens() -> None:
    from types import SimpleNamespace

    # Runner exposing the canonical scheduler config field.
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        vllm_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
    )
    graph_runner = StubPrefillRunner(runner)
    assert max(graph_runner.buckets) <= 512
    assert 512 in graph_runner.buckets
    assert 8192 not in graph_runner.buckets

    # Runner without the config field: buckets unchanged (no-op).
    graph_runner = StubPrefillRunner(MockModelRunner(), buckets=[256, 1024])
    assert graph_runner.buckets == [256, 1024]


def test_platform_bucket_config() -> None:
    from vllm_gr.v1.worker.prefill_graph_common import (
        DEFAULT_PREFILL_BUCKETS,
        get_default_buckets,
    )

    assert get_default_buckets() == DEFAULT_PREFILL_BUCKETS
    for buckets, bound, expected in (
        ([256, 512, 768, 1024], None, [256, 512, 768, 1024]),
        ([256, 512, 768, 1024], 1024, [1, 16, 256, 512, 768, 1024]),
        ([8], 1024, [1, 8]),
    ):
        config = engine_config(prefill_token_buckets=buckets, prefill_kv_bound=bound)
        assert get_default_buckets(config) == expected


@pytest.mark.parametrize(  # type: ignore[misc]
    "options,match",
    [
        ({"prefill_token_buckets": [0]}, "positive integer"),
        ({"prefill_token_buckets": []}, "nonempty"),
        ({"prefill_token_buckets": [256, 1024, 512]}, "strictly increasing"),
        ({"beam_batch_sizes": [9]}, "1..8"),
    ],
)
def test_prefill_bucket_config_validation(options: Any, match: Any) -> None:
    with pytest.raises(ValueError, match=match):
        engine_config(**options)


def test_opt_in_graded_b4_prefill_graph_config() -> None:
    from vllm_gr.v1.worker.prefill_graph_common import (
        get_default_buckets,
        get_prefill_graph_capture_num_reqs,
    )

    buckets = [256, 512, 1024, 2048, 4096, 8192, 12288, 24576]
    config = engine_config(prefill_token_buckets=buckets, beam_batch_sizes=[4])
    assert get_default_buckets(config) == buckets
    assert get_prefill_graph_capture_num_reqs(config) == (4,)


@pytest.mark.parametrize("sizes", [[1, 2, 4], [3, 5, 6, 7, 8]])  # type: ignore[misc]
def test_prefill_capture_policy_and_explicit_wider_sizes(sizes: Any) -> None:
    from vllm_gr.v1.worker.prefill_graph_common import (
        get_prefill_graph_capture_num_reqs,
    )

    assert get_prefill_graph_capture_num_reqs() == (1, 2, 4)
    assert get_prefill_graph_capture_num_reqs(engine_config(beam_batch_sizes=sizes)) == tuple(sizes)


def test_base_runner_explicit_buckets_clamp_to_max_model_len() -> None:
    """The base runner clamps explicit buckets to the per-request model length."""
    from dataclasses import replace
    from types import SimpleNamespace

    from vllm_gr.config import GRConfig
    from vllm_gr.config.models import DeploymentOptions

    runner = MockModelRunner()
    config = GRConfig(beam_max_width=4)
    config.write_to_vllm_config(runner.vllm_config)
    setattr(runner, "scheduler_config", SimpleNamespace(max_num_batched_tokens=24))
    setattr(runner, "model_config", SimpleNamespace(max_model_len=8))

    assert StubPrefillRunner(runner, buckets=[4, 8, 12, 24]).buckets == [4, 8]
    # A configured GR bucket list does not lift the per-request clamp.
    replace(
        config, deployment=DeploymentOptions(prefill_token_buckets=(4, 8, 12, 24))
    ).write_to_vllm_config(runner.vllm_config)
    assert StubPrefillRunner(runner, buckets=[4, 8, 12, 24]).buckets == [4, 8]


def test_get_max_context_len() -> None:
    from types import SimpleNamespace

    from vllm_gr.v1.worker.prefill_graph_common import get_max_context_len

    runner: Any = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=SimpleNamespace(max_model_len=40960),
    )
    assert get_max_context_len(runner) == 40960

    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=None,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192)),
    )
    assert get_max_context_len(runner) == 8192

    assert get_max_context_len(MockModelRunner()) == 0


def test_prefill_runner_init_propagates_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static buffer allocation failures propagate to worker startup."""

    def fail_full(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("no memory")

    monkeypatch.setattr(torch, "full", fail_full)
    with pytest.raises(RuntimeError, match="no memory"):
        StubPrefillRunner(MockModelRunner(), buckets=[512])


@pytest.mark.l1  # type: ignore[misc]
def test_scheduled_requests_are_fresh() -> None:
    """Dense-Prefill graphs replay only when no scheduled request has computed tokens."""
    import numpy as np

    def batch(computed: list[int], scheduled: Any) -> tuple[Any, Any]:
        runner = SimpleNamespace(
            input_batch=SimpleNamespace(
                num_computed_tokens_cpu=np.array(computed),
                req_id_to_index={"rA": 2, "rB": 0},
            )
        )
        return runner, SimpleNamespace(num_scheduled_tokens=scheduled)

    fresh = prefill_graph_common.scheduled_requests_are_fresh
    # Scattered rows: the unscheduled row 1 carries context and is ignored.
    assert fresh(*batch([0, 300, 0], {"rA": 4, "rB": 4})) is True
    # A cached-Prefill suffix is a prefill-phase row but not fresh.
    assert fresh(*batch([0, 300, 32], {"rA": 4, "rB": 4})) is False
    assert fresh(*batch([0, 0, 0], {"rA": 4, "missing": 4})) is False
    assert fresh(*batch([0, 0, 0], {})) is False
    # Legacy positional list form.
    assert fresh(*batch([0, 0, 7], [4, 4])) is True
    assert fresh(*batch([0, 5, 0], [4, 4])) is False


pytestmark = pytest.mark.cpu_test
