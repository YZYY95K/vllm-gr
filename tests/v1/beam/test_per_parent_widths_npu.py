# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="misc,no-untyped-call"
"""Host regressions for NPU independent candidate and survivor widths."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintOutput

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def _stage_candidates(batch: int, width: int, k: int, stage: int) -> ConstraintOutput:
    tokens = []
    scores = []
    for request in range(batch):
        preferred = 0 if request % 2 == 0 else width - 1
        for parent in range(width):
            tokens.append(
                [1000 * request + 100 * stage + 10 * parent + column for column in range(k)]
            )
            scores.append(
                [
                    -(column + 1) / 32 - stage / 1024
                    if parent == preferred
                    else -(8 + 2 * parent + column / 32 + stage / 1024)
                    for column in range(k)
                ]
            )
    return ConstraintOutput(
        token_ids=torch.tensor(tokens, dtype=torch.int32),
        logprobs=torch.tensor(scores, dtype=torch.float32),
        valid_mask=torch.ones(batch * width, k, dtype=torch.bool),
    )


def _scalar_select(
    sequences: list[list[list[int]]],
    scores: list[list[float]],
    histories: list[list[list[int]]],
    candidates: ConstraintOutput,
    output_width: int,
    stage: int,
    last: bool,
) -> tuple[list[Any], list[Any], list[Any], list[Any], list[Any]]:
    """Enumerate all parent/candidate pairs without production selection helpers."""
    input_width = len(scores[0])
    k = candidates.token_ids.shape[1]
    token_rows = candidates.token_ids.tolist()
    score_rows = candidates.logprobs.tolist()
    mask_rows = candidates.valid_mask.tolist()
    next_sequences, next_scores, next_histories, next_parents, next_tokens = [], [], [], [], []
    for request, parent_scores in enumerate(scores):
        ranked = []
        for parent, parent_score in enumerate(parent_scores):
            row = request * input_width + parent
            for column in range(k):
                if mask_rows[row][column]:
                    ranked.append(
                        (parent_score + score_rows[row][column], parent, token_rows[row][column])
                    )
        ranked.sort(key=lambda item: item[0], reverse=True)
        winners = ranked[:output_width]
        # These binary-fraction fixtures intentionally have no score ties.
        assert len({item[0] for item in ranked}) == len(ranked)
        request_sequences, request_histories = [], []
        for _, parent, token in winners:
            sequence = sequences[request][parent].copy()
            history = histories[request][parent].copy()
            sequence[stage] = token
            history[stage] = parent
            request_sequences.append(sequence)
            request_histories.append(history)
        next_sequences.append(request_sequences)
        next_histories.append(request_histories)
        next_scores.append([item[0] for item in winners])
        next_parents.append([item[1] for item in winners])
        next_tokens.append([item[2] for item in winners])
    return next_sequences, next_scores, next_histories, next_parents, next_tokens


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize(
    "widths,ks", [((4, 4, 4), (4, 3, 1)), ((2, 4, 3), (2, 3, 1)), ((4, 3, 2), (4, 1, 3))]
)
def test_independent_k_selection_and_parent_kv_match_scalar_reference(
    batch: int, widths: tuple[int, ...], ks: tuple[int, ...]
) -> None:
    from vllm_gr.v1.worker.npu.v2.beam_state import PackedSuffixKV, advance_beams

    scores = [[-(beam + 1) / 8 for beam in range(widths[0])] for _ in range(batch)]
    tokens = [[1000 * row + beam for beam in range(widths[0])] for row in range(batch)]
    state, _ = advance_beams(
        None,
        torch.tensor(tokens),
        torch.tensor(scores),
        torch.ones(batch, ks[0], dtype=torch.bool),
        batch_size=batch,
        output_width=widths[0],
    )
    sequences = [[[token, 0, 0] for token in row] for row in tokens]
    histories = [[[0, 0, 0] for _ in row] for row in tokens]

    def bank(width: int) -> PackedSuffixKV:
        return PackedSuffixKV(
            ("layer0", "layer1"), batch, width, 1, 3, 2, device="cpu", dtype=torch.float32
        )

    source = bank(widths[0])
    source.storage.copy_(torch.arange(source.storage.numel()).reshape_as(source.storage))
    for stage in (1, 2):
        candidate = _stage_candidates(batch, widths[stage - 1], ks[stage], stage)
        sequences, scores, histories, parents, tokens = _scalar_select(
            sequences, scores, histories, candidate, widths[stage], stage, stage == 2
        )
        state, actual_parents = advance_beams(
            state,
            candidate.token_ids,
            candidate.logprobs,
            candidate.valid_mask,
            batch_size=batch,
            output_width=widths[stage],
        )
        assert actual_parents.tolist() == parents
        assert state.latest_token_ids.tolist() == tokens
        assert state.sequences.tolist() == [[seq[: stage + 1] for seq in row] for row in sequences]
        assert state.parent_history.tolist() == [
            [seq[: stage + 1] for seq in row] for row in histories
        ]
        torch.testing.assert_close(state.scores, torch.tensor(scores), rtol=0, atol=0)
        if stage == 1:
            original = source.storage.clone()
            target = source if widths[stage] == widths[stage - 1] else bank(widths[stage])
            source.reorder_to(
                target, actual_parents, source.new_scratch() if target is source else None
            )
            for row, indices in enumerate(parents):
                torch.testing.assert_close(
                    target.storage[:, :, row], original[:, :, row, indices], rtol=0, atol=0
                )
            source = target
