# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc"
"""CPU-only checks for the opt-in E2E diagnostic observer."""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from tests.e2e.npu_beam_diagnostics import NPUV2BeamTrace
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
    from vllm_gr.v1.beam.dispatch import GR_STAGE_OUTPUT_ATTR
    from vllm_gr.v1.beam.execution_batch import BeamBatchExecutionView

    ids = tuple(f"r{i}" for i in range(batch_size))
    view = SimpleNamespace(
        stage_index=0,
        kind="prefill",
        input_width=1,
        output_width=2,
        candidate_top_k=2,
        request_ids=ids,
    )
    monkeypatch.setattr(BeamBatchExecutionView, "from_stage_metadata", lambda _: view)
    graph = SimpleNamespace(
        replays={"TND": 0, "piecewise_decode": 0}, last_prefill_replay=("TND", 8)
    )

    def forward(*args: Any) -> str:
        if fails:
            raise RuntimeError("forward failed")
        if mode != "NONE":
            graph.replays["TND" if mode == "FULL" else "piecewise_decode"] += 1
        return "observed"

    lengths = (2,) * batch_size
    offsets = tuple(range(0, 2 * batch_size + 1, 2))
    tokens = tuple(range(10, 10 + 2 * batch_size))
    positions = (0, 1) * batch_size
    attention = SimpleNamespace(query_start_loc=offsets, seq_lens=lengths)
    batch = SimpleNamespace(req_ids=ids)
    runtime = SimpleNamespace(
        _forward=forward, graph_manager=graph, prepare_inputs=lambda: ({}, batch)
    )

    def execute(frame: Any) -> Any:
        runtime.prepare_inputs()
        return runtime._forward(tokens, positions, (), attention)

    owner = SimpleNamespace(execute=execute)
    runtime.beam_execution = owner
    runner = SimpleNamespace(
        _gr_ascend_beam=runtime, model_config=SimpleNamespace(enforce_eager=False)
    )
    probe = NPUV2BeamTrace(runner, capture_prefill_inputs=True)
    metadata = SimpleNamespace(
        session_init=None,
        session_id="batch",
        owner_generation=1,
        beam_params=SimpleNamespace(beam_width=2, dynamic_beam_widths=None),
        output_options=SimpleNamespace(num_return_sequences=2),
    )
    frame = SimpleNamespace(**{GR_STAGE_OUTPUT_ATTR: {"batch": metadata}})
    try:
        if fails:
            with pytest.raises(RuntimeError, match="forward failed"):
                owner.execute(frame)
        else:
            assert owner.execute(frame) == "observed"
    finally:
        events = probe.finish()
    assert owner.execute is execute and runtime._forward is forward
    (event,) = events
    assert event["input_request_ids"] == list(ids)
    if not fails:
        assert event["input_ids"] == list(tokens)
        assert event["positions"] == list(positions)
        assert event["attention"] == {"query_start_loc": list(offsets), "seq_lens": list(lengths)}
        assert event["runtime_mode"] == mode
        assert event["padded_tokens"] == (8 if mode == "FULL" else len(tokens))
        assert event["gr_prefill_replay_delta"] == ({"8": 1} if mode == "FULL" else {})
    json.dumps(events, allow_nan=False)


pytestmark = pytest.mark.cpu_test
