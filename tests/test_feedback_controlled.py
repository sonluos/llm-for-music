"""Controlled initialization, fixed-frequency enforcement and locked data split."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from llm_music.feedback import EnergyTarget, FeedbackConfig
from llm_music.feedback_controlled import DeviceTokenizer, controlled_initial, controlled_prompt, run_controlled


@pytest.fixture
def initial():
    t = torch.arange(44100, dtype=torch.float64) / 44100
    x = .1 * torch.sin(2 * torch.pi * 210 * t) + .03 * torch.sin(2 * torch.pi * 1200 * t)
    return x, controlled_initial(x, 44100, "저음을 3dB 줄여줘", EnergyTarget("low", -3))


def test_naive_initial_is_not_a_fake_llm_call(initial):
    x, result = initial
    assert result.calls == []
    assert result.steps[0]["params"] == {"effect": "low_shelf", "freq_hz": 150., "gain_db": -3}
    assert result.to_dict()["initial_inference_seconds"] == 0
    assert abs(result.steps[0]["error_db"]) > .5


def test_fixed_corner_violation_is_logged_and_never_repaired(initial):
    x, result = initial
    loop = run_controlled(x, 44100, result, "llm", lambda p: '{"effect":"low_shelf","freq_hz":20000,"gain_db":-5}')
    assert not loop.success and loop.failure_reason == "invalid_feedback_prediction"
    assert len(loop.calls) == 2 and loop.corrections == 0
    assert "fixed_corner_violation" in loop.calls[-1]["error"]
    assert json.loads(loop.calls[-1]["raw"])["freq_hz"] == 20000


def test_llm_gain_is_used_verbatim_with_no_numeric_solver(initial):
    x, result = initial
    loop = run_controlled(x, 44100, result, "llm", lambda p: '{"effect":"low_shelf","freq_hz":150,"gain_db":-5.123}')
    assert all(s["params"]["gain_db"] == -5.123 for s in loop.steps[1:])
    assert result.corrections == 0


def test_compact_feedback_has_measurements_and_no_python_answer(initial):
    x, result = initial
    compact, long = controlled_prompt(result, "compact"), controlled_prompt(result, "long")
    assert len(compact) < len(long)
    assert "Actual measured change:" in compact and "Error (target minus actual):" in compact
    assert "Current gain: -3.000" in compact and "recommended_gain" not in compact


def test_secant_is_independent_and_can_handle_low_sensitivity(initial):
    x, result = initial
    unit = run_controlled(x, 44100, result, "numeric_unit")
    secant = run_controlled(x, 44100, result, "numeric_secant")
    assert not unit.calls and not secant.calls
    assert abs(secant.steps[-1]["error_db"]) < abs(unit.steps[-1]["error_db"])
    assert secant.corrections <= 3
    assert all(s["params"]["freq_hz"] == 150 for s in secant.steps)


def test_study_split_and_selection_are_declared_before_evaluation():
    path = Path(__file__).parents[1] / "scripts/benchmark_feedback_controlled.py"
    spec = importlib.util.spec_from_file_location("controlled_study", path)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    design = study.design()
    assert len(design["development"]) == 12 and len(design["heldout"]) == 36
    assert {c["target_db"] for c in design["development"]} == {-3., 3.}
    assert not {c["target_db"] for c in design["development"]} & {c["target_db"] for c in design["heldout"]}
    assert not {c["noise_seed"] for c in design["development"]} & {c["noise_seed"] for c in design["heldout"]}
    assert all(c["id"].startswith("test-") for c in design["heldout"])
    assert "success rate" in design["selection_rule"]


@pytest.mark.integration
def test_actual_generator_with_device_tokenizer_and_controlled_feedback(initial):
    from llm_music.baseline_model import get_model_and_tokenizer, generate_with_model
    model, tokenizer = get_model_and_tokenizer()
    adapted = DeviceTokenizer(tokenizer, next(model.parameters()).device)
    x, _ = initial
    start = controlled_initial(x, 44100, "저음을 3dB 줄여줘", EnergyTarget("low", -3),
                               FeedbackConfig(max_corrections=1))
    result = run_controlled(x, 44100, start, "llm",
                           lambda p: generate_with_model(p, model, adapted, max_new_tokens=96), "compact")
    assert result.calls and result.calls[0]["raw"] is not None
    assert "Actual measured change:" in result.calls[0]["prompt"]
    assert result.corrections <= 1
