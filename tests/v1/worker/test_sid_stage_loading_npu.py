# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Catalog-free SID maps share the existing runner projection lifecycle."""

from types import SimpleNamespace
from typing import Any, NoReturn

import pytest
import torch

from vllm_gr.v1.worker.model_runner_patch import (
    make_load_model_with_constraint_backend,
)


def _runner() -> SimpleNamespace:
    config = {
        "gr": {
            "worker_decision": True,
            "beam_width": [4] * 3,
            "max_decode_steps": 3,
            "sid_stage_vocab": True,
            "constraint_mode": "none",
            "constraint_table": None,
            "candidate_width": [4] * 3,
        },
        "attention-config": {"backend": "CUSTOM"},
    }
    return SimpleNamespace(
        model=torch.nn.Module(),
        vllm_config=SimpleNamespace(additional_config={"vllm_gr": config}),
        model_config=SimpleNamespace(get_vocab_size=lambda: 40),
        device=torch.device("npu:0") if hasattr(torch, "npu") else "npu:0",
        model_memory_usage=100,
    )


def test_shared_cuda_loader_does_not_create_npu_sid_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm.tokenizers

    runner = _runner()
    runner.device = "cuda:0"
    runner.vllm_config.additional_config["vllm_gr"]["gr"]["sid_stage_vocab"] = False

    def forbidden(*args: Any) -> NoReturn:
        raise AssertionError("CUDA loading must not initialize NPU SID state")

    monkeypatch.setattr(vllm.tokenizers, "cached_tokenizer_from_config", forbidden)
    assert make_load_model_with_constraint_backend(lambda actual: "loaded")(runner) == "loaded"
    assert not hasattr(runner, "_gr_npu_sid_stage_vocab")


@pytest.mark.l1  # type: ignore[misc]
@pytest.mark.parametrize("project", [True, False])  # type: ignore[misc]
@pytest.mark.parametrize("hf_vocab_size", [16, 48])  # type: ignore[misc]
def test_sid_maps_load_without_catalog_and_close(project: bool, hf_vocab_size: int) -> None:
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.worker.npu.v2.beam_runner import AscendBeamExecution
    from vllm_gr.v1.worker.npu.v2.candidates import select_sid_stage_candidates

    model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=torch.arange(40, dtype=torch.float32).reshape(40, 1)),
        logits_processor=SimpleNamespace(scale=1.0, soft_cap=None),
    )
    runner = SimpleNamespace(
        get_model=lambda: model,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(vocab_size=hf_vocab_size),
                get_vocab_size=lambda: 40,
            )
        ),
        device=torch.device("cpu"),
    )
    tokenizer = SimpleNamespace(
        get_vocab=lambda: {"<s_a_1>": 39, "<s_a_0>": 2, "<s_b_0>": 8, "<s_c_0>": 21}
    )
    execution = AscendBeamExecution(
        runner, GRConfig(), {"sid_stage_vocab": True, "stage_lm_head": project}, tokenizer=tokenizer
    )
    assert execution.constraint_backend is None
    assert [ids.tolist() for ids in execution.sid_vocab.stage_token_ids] == [[2, 39], [8], [21]]
    hidden = torch.ones(1, 1)
    full_logits = torch.nn.functional.linear(hidden, model.lm_head.weight)
    projection = execution.projection
    if project:
        logits = projection.compute_logits(hidden, 0)
        torch.testing.assert_close(logits, full_logits[:, [2, 39]])
    else:
        assert projection is None
        logits = full_logits
    result = select_sid_stage_candidates(
        logits, torch.ones(1), 2, 0, execution.sid_vocab, compact_logits=project
    )
    assert execution.sid_vocab.full_vocab_size == full_logits.shape[1]
    assert result.token_ids.tolist() == [[39, 2]]
    execution.close()
    execution.close()
    assert execution.sid_vocab is None and execution.projection is None
    if project:
        assert projection.weights == () and projection.biases == ()


pytestmark = pytest.mark.cpu_test
