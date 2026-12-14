# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# mypy: disable-error-code="no-untyped-call,no-any-return"
"""OneRec prompts, prefill checks, constraint artifacts and public outputs for NPU tests."""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import product
from pathlib import Path
from typing import Any, cast

import pytest

from tests.helpers.paths import TESTS_DIR

BEAM_WIDTH = 8
BEGIN_TOKEN = "<|sid_begin|>"
END_TOKEN = "<|sid_end|>"


def prompt_tokens(tokenizer: Any, length: int) -> list[int]:
    source_path = TESTS_DIR / "resources/single_one_rec_prompt.txt"
    source = tokenizer.encode(source_path.read_text(encoding="utf-8"), add_special_tokens=False)
    newline = tokenizer.encode("\n", add_special_tokens=False)
    assert len(newline) == 1
    if len(source) >= length:
        return [int(token) for token in source[-length:]]
    return [int(newline[0])] * (length - len(source)) + [int(token) for token in source]


def padded_prefill_requested(env: Mapping[str, str]) -> bool:
    return env.get("VLLM_GR_TEST_PADDED_PREFILL") == "1"


def graph_test_settings(env: Mapping[str, str]) -> dict[str, list[int]]:
    if padded_prefill_requested(env):
        return {"prefill_token_buckets": [384]}
    return {"prefill_token_buckets": [128, 256]}


def comparison_prompts(tokenizer: Any, *, exact_prefill: bool) -> list[list[int]]:
    if not exact_prefill:
        return [prompt_tokens(tokenizer, length) for length in (128, 160)]
    # The public API appends one SID begin token to each distinct 127-token prompt.
    prompts = [prompt_tokens(tokenizer, 127), prompt_tokens(tokenizer, 159)[:127]]
    assert all(len(prompt) == 127 for prompt in prompts)
    assert prompts[0] != prompts[1], "exact-bucket coverage needs distinct prompts"
    return prompts


def assert_exact_prefill(prefill: dict[str, Any], label: str) -> None:
    assert prefill["actual_tokens"] == prefill["padded_tokens"] == 256, label
    assert prefill["input_ids_shape"] == prefill["positions_shape"] == [256], label
    assert prefill["attention"]["query_start_loc"] == [0, 128, 256], label
    assert prefill["attention"]["seq_lens"] == [128, 128], label
    replay = prefill["gr_prefill_replay_delta"]
    if prefill["enforce_eager"]:
        assert prefill["runtime_mode"] == "NONE", label
        assert not replay, label
    else:
        assert prefill["runtime_mode"] == "FULL", label
        assert replay == {"256": 1}, f"{label}: expected exact Prefill replay, got {replay}"
    print(f"NPU exact Prefill: {label}; actual=256; bucket=256; replay={replay}", flush=True)


def build_constraint_artifact(
    model: str,
    artifact: Path,
    *,
    beam_width: int = BEAM_WIDTH,
) -> tuple[Any, str, str, set[tuple[int, int, int]]]:
    from transformers import AutoConfig, AutoTokenizer

    from vllm_gr.constraints.artifact import save_constraint_table_artifact
    from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
    from vllm_gr.constraints.json_compiler import compile_relations_json
    from vllm_gr.constraints.tokenizer_digest import compute_tokenizer_digest

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    vocab_size = AutoConfig.from_pretrained(model, trust_remote_code=True).vocab_size
    triples = [
        [f"<s_a_{a}>", f"<s_b_{b}>", f"<s_c_{c}>"]
        for a, b, c in product(range(beam_width), range(4), range(4))
    ]
    tokenizer_digest = compute_tokenizer_digest(tokenizer)
    table = ConstraintTableArtifactCompiler(
        tokenizer,
        vocab_size,
        tokenizer_digest=tokenizer_digest,
    ).compile(compile_relations_json(triples))
    digest = save_constraint_table_artifact(table, artifact)
    legal = {
        tuple(int(token) for token in tokenizer.convert_tokens_to_ids(triple)) for triple in triples
    }
    return (
        tokenizer,
        cast(str, digest),
        cast(str, tokenizer_digest),
        cast(set[tuple[int, int, int]], legal),
    )


def assert_public_outputs(
    tokenizer: Any,
    prompts: list[list[int]],
    outputs: list[Any],
    legal: set[tuple[int, int, int]],
    steps: int,
) -> None:
    begin = int(tokenizer.convert_tokens_to_ids(BEGIN_TOKEN))
    end = int(tokenizer.convert_tokens_to_ids(END_TOKEN))
    legal_prefixes = {tokens[:steps] for tokens in legal}

    assert len(outputs) == len(prompts)
    for prompt, output in zip(prompts, outputs, strict=True):
        assert len(output.sequences) == BEAM_WIDTH
        scores = []
        generated = []
        for sequence in output.sequences:
            tokens = [int(token) for token in sequence.tokens]
            assert tokens[: len(prompt)] == prompt
            suffix = tokens[len(prompt) :]
            assert suffix[0] == begin and suffix[-1] == end
            assert len(suffix) == steps + 2
            semantic = tuple(suffix[1:-1])
            assert semantic in legal_prefixes, (
                f"illegal N={steps} prefix ids={semantic}, "
                f"tokens={tokenizer.convert_ids_to_tokens(list(semantic))}"
            )
            assert sequence.finish_reason == "length"
            assert sequence.stop_reason is None
            assert math.isfinite(sequence.cum_logprob)
            scores.append(float(sequence.cum_logprob))
            generated.append(semantic)
        assert all(left >= right for left, right in zip(scores, scores[1:]))
        assert len(set(generated)) == BEAM_WIDTH


def assert_batch_equal(reference: list[Any], candidate: list[Any], label: str) -> None:
    for row, (left, right) in enumerate(zip(reference, candidate, strict=True)):
        assert [list(seq.tokens) for seq in right.sequences] == [
            list(seq.tokens) for seq in left.sequences
        ], f"{label}: ordered tokens differ, request={row}"
        assert [float(seq.cum_logprob) for seq in right.sequences] == pytest.approx(
            [float(seq.cum_logprob) for seq in left.sequences], abs=1e-4, rel=1e-5
        ), f"{label}: scores differ, request={row}"
