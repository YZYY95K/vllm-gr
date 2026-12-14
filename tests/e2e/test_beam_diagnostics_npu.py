# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""CPU-only checks for the opt-in E2E diagnostic observer."""

import json
from enum import Enum
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.e2e.npu_beam_diagnostics import NPUForwardTrace
from tests.helpers.onerec_npu import (
    assert_exact_prefill,
    comparison_prompts,
    graph_test_settings,
)


def test_exact_prefill_inputs_and_opt_in_padding() -> None:
    tokens = list(range(160))

    class Tokenizer:
        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            return [10] if text == "\n" else tokens

    tokenizer = Tokenizer()
    prompts = comparison_prompts(tokenizer, exact_prefill=True)
    assert prompts == [tokens[-127:], tokens[1:128]]
    legacy = comparison_prompts(tokenizer, exact_prefill=False)
    assert legacy == [tokens[-128:], tokens]
    assert graph_test_settings({}) == {"prefill_token_buckets": [128, 256]}
    assert graph_test_settings({"VLLM_GR_TEST_PADDED_PREFILL": "1"}) == {
        "prefill_token_buckets": [384],
    }


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        {"padded_tokens": 384},
        {"gr_prefill_replay_delta": {}},
        {"gr_prefill_replay_delta": {"384": 1}},
        {"runtime_mode": "NONE"},
    ],
)
def test_exact_prefill_requires_real_replay(mutation: dict[str, Any] | None) -> None:
    prefill = dict(
        actual_tokens=256,
        padded_tokens=256,
        input_ids_shape=[256],
        positions_shape=[256],
        attention=dict(query_start_loc=[0, 128, 256], seq_lens=[128, 128]),
        enforce_eager=False,
        runtime_mode="FULL",
        gr_prefill_replay_delta={"256": 1},
    )
    if mutation:
        with pytest.raises(AssertionError):
            assert_exact_prefill(dict(prefill, **mutation), "invalid control")
    else:
        assert_exact_prefill(prefill, "compiled exact bucket")
        assert_exact_prefill(
            dict(prefill, enforce_eager=True, runtime_mode="NONE", gr_prefill_replay_delta={}),
            "eager exact input",
        )


@pytest.mark.parametrize(
    ("mode", "batch_size"),
    [("NONE", 2), ("PIECEWISE", 2), ("FULL", 2), ("FULL", 1)],
)
@pytest.mark.parametrize("fails", [False, True])
def test_forward_probe_observes_real_arguments_and_restores(
    mode: str,
    batch_size: int,
    fails: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Mode(Enum):
        NONE = 0
        PIECEWISE = 1
        FULL = 2
        VLLM_COMPILE = 3
        FULL_AND_PIECEWISE = 4

    calls = []
    sentinel = object()
    input_ids = torch.tensor([10, 11, 12, 13, 0, 0])
    positions = torch.tensor([0, 1, 0, 1, 0, 0])
    query_offsets = [0, 4] if batch_size == 1 else [0, 2, 4]
    query_start = torch.tensor(query_offsets)
    context = SimpleNamespace(
        cudagraph_runtime_mode=Mode[mode],
        skip_compiled=False,
        batch_descriptor=SimpleNamespace(num_tokens=6, uniform=False),
        attn_metadata={"layer.0": SimpleNamespace(query_start_loc=query_start)},
    )

    class Runner:
        _prefill_graph_runner: Any

        def _model_forward(self, num_tokens_padded: int, input_ids: Any, positions: Any) -> Any:
            calls.append((num_tokens_padded, input_ids, positions))
            # Simulate an optional GR Prefill interceptor and reused buffers.
            self._prefill_graph_runner._replays_by_bucket[6] += 1
            input_ids.fill_(99)
            query_start.fill_(99)
            if fails:
                raise ValueError("original forward error")
            return sentinel

    runner: Any = Runner()
    runner._prefill_graph_runner = SimpleNamespace(_replays_by_bucket={6: 2})
    runner.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            mode=Mode.VLLM_COMPILE,
            cudagraph_mode=Mode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[6],
        )
    )
    runner.model_config = SimpleNamespace(enforce_eager=False)
    runner.model = sentinel
    runner.input_batch = SimpleNamespace(req_ids=[f"r{row}" for row in range(batch_size)])
    runner._gr_npu_stage_plan = SimpleNamespace(
        execution=SimpleNamespace(batch_size=batch_size, stage_index=0, kind="prefill"),
        model_token_count=4,
    )
    # Exercise both inherited methods and existing instance overrides.
    if fails:
        runner._model_forward = runner._model_forward
    original_override = vars(runner).get("_model_forward")
    probe = NPUForwardTrace(runner, lambda: context, batch_size=batch_size)
    try:
        with monkeypatch.context() as guard:

            def forbidden(*args: Any, **kwargs: Any) -> None:
                raise AssertionError("host transfer inside model forward")

            guard.setattr(torch.Tensor, "cpu", forbidden)
            guard.setattr(torch.Tensor, "tolist", forbidden)
            if fails:
                with pytest.raises(ValueError, match="original forward error"):
                    runner._model_forward(6, input_ids, positions=positions)
            else:
                assert runner._model_forward(6, input_ids, positions=positions) is sentinel
    finally:
        events = probe.finish()
    assert probe.finish() == []
    assert vars(runner).get("_model_forward") is original_override
    assert len(calls) == 1 and calls[0][1] is input_ids and calls[0][2] is positions
    event = events[0]
    assert event["input_ids"] == [10, 11, 12, 13, 0, 0]
    assert event["positions"] == [0, 1, 0, 1, 0, 0]
    assert event["attention"]["query_start_loc"] == query_offsets
    assert event["attention"]["slot_mapping"] is None  # Missing is not fabricated.
    assert "computed_tokens" not in event and "block_table" not in event["attention"]
    assert event["runtime_mode"] == mode
    assert event["configured_graph_mode"] == "FULL_AND_PIECEWISE"
    assert event["actual_tokens"] == 4 and event["padded_tokens"] == 6
    assert event["gr_prefill_replay_delta"] == {"6": 1}
    json.dumps(events, allow_nan=False)


pytestmark = pytest.mark.cpu_test
