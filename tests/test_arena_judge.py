import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from nemo_skills.inference.eval.arena_judge import ArenaJudgeTask
from nemo_skills.inference.generate import GenerationTask


def test_arena_judge_preserves_api_reported_token_usage_for_both_directions():
    task = ArenaJudgeTask.__new__(ArenaJudgeTask)
    task.cfg = SimpleNamespace(
        sanitize_generations=False,
        generation_key="judgement",
        add_generation_stats=True,
    )
    api_outputs = [
        {
            "generation": "[[A>B]]",
            "num_input_tokens": 100,
            "num_generated_tokens": 10,
            "num_reasoning_tokens": 6,
            "num_answer_tokens": 4,
        },
        {
            "generation": "[[B>A]]",
            "num_input_tokens": 120,
            "num_generated_tokens": 12,
            "num_reasoning_tokens": 7,
            "num_answer_tokens": 5,
        },
    ]
    data = {"generation": "candidate", "baseline_answer": "baseline"}

    with patch.object(GenerationTask, "process_single_datapoint", AsyncMock(side_effect=api_outputs)):
        result = asyncio.run(task.process_single_datapoint(data, [data]))

    assert result["judgement-gen-base"] == "[[A>B]]"
    assert result["judgement-base-gen"] == "[[B>A]]"
    assert result["num_input_tokens-gen-base"] == 100
    assert result["num_input_tokens-base-gen"] == 120
    assert result["num_input_tokens"] == 220
    assert result["num_generated_tokens-gen-base"] == 10
    assert result["num_generated_tokens-base-gen"] == 12
    assert result["num_generated_tokens"] == 22
    assert result["num_reasoning_tokens"] == 13
    assert result["num_answer_tokens"] == 9
