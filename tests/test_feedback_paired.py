"""Real initial prediction semantics, shared state and blinded information flow."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from llm_music.feedback import EnergyTarget, FeedbackConfig
from llm_music.feedback_controlled import run_controlled
from llm_music.feedback_paired import blind_prompt, predict_once, run_blind


@pytest.fixture
def audio():
    t = torch.arange(44100, dtype=torch.float64) / 44100
    return .1 * torch.sin(2 * torch.pi * 210 * t) + .03 * torch.sin(2 * torch.pi * 1200 * t)


def response(gain=-3., freq=150.):
    return json.dumps({"effect": "low_shelf", "freq_hz": freq, "gain_db": gain})


def test_initial_gain_is_generated_not_assigned_from_target(audio):
    prompts = []
    def generate(prompt):
        prompts.append(prompt)
        return response(-7.125)
    result = predict_once(audio, 44100, "저음을 3dB 줄여줘", EnergyTarget("low", -3), generate)
    assert result.steps[0]["params"]["gain_db"] == -7.125
    assert len(result.calls) == 1 and result.calls[0]["stage"] == 0
    assert "Original audio features" in prompts[0]
    assert "No processed-audio measurements are available" in prompts[0]
    assert "Actual measured change:" not in prompts[0]
    assert "Error (target minus actual):" not in prompts[0]


def test_blind_prompt_does_not_read_measurements(audio):
    initial = predict_once(audio, 44100, "cut", EnergyTarget("low", -3), lambda p: response())
    changed = copy.deepcopy(initial)
    changed.steps[0].update(delta_db=123.456789, error_db=-456.789012,
                             energies={"low": 987.654321}, band_changes_db={"low": 777.123})
    assert blind_prompt(initial) == blind_prompt(changed)
    assert "Actual measured change: unavailable" in blind_prompt(initial)
    assert "measured_db" not in blind_prompt(initial)


def test_same_actual_initial_is_shared_and_branches_do_not_regenerate(audio):
    initial_calls = []
    def generate(prompt):
        initial_calls.append(prompt)
        return response(-1)
    initial = predict_once(audio, 44100, "cut", EnergyTarget("low", -3), generate,
                           FeedbackConfig(max_corrections=1))
    blind = run_blind(audio, 44100, initial, lambda p: response(-4))
    feedback = run_controlled(audio, 44100, initial, "llm", lambda p: response(-5), "compact")
    assert len(initial_calls) == 1
    assert initial.steps[0] == blind.steps[0] == feedback.steps[0]
    assert initial.calls[0] == blind.calls[0] == feedback.calls[0]
    assert len(initial.calls) == 1 and initial.corrections == 0
    assert blind.steps[-1]["params"]["gain_db"] == -4
    assert feedback.steps[-1]["params"]["gain_db"] == -5


def test_invalid_initial_is_not_replaced_for_any_condition(audio):
    initial = predict_once(audio, 44100, "cut", EnergyTarget("low", -3), lambda p: response(-3, 20000))
    assert initial.failure_reason == "invalid_initial_prediction"
    assert len(initial.calls) == 2 and not initial.steps
    blind = run_blind(audio, 44100, initial, lambda p: pytest.fail("cannot fix without an initial DSP measurement"))
    feedback = run_controlled(audio, 44100, initial, "llm", lambda p: pytest.fail("must share failure"), "compact")
    assert not blind.success and not feedback.success
    assert blind.failure_reason == feedback.failure_reason == initial.failure_reason


def test_initial_success_stops_all_branches(audio):
    initial = predict_once(audio, 44100, "no change", EnergyTarget("low", 0), lambda p: response(0))
    assert initial.success
    blind = run_blind(audio, 44100, initial, lambda p: pytest.fail("already achieved"))
    assert blind.success and blind.corrections == 0 and len(blind.calls) == 1


def test_paired_design_is_fresh_and_metrics_do_not_reward_missing_endpoints(audio):
    path = Path(__file__).parents[1] / "scripts/benchmark_feedback_paired.py"
    spec = importlib.util.spec_from_file_location("paired_study", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    plan = script.design()
    assert len(plan["cases"]) == 36
    assert all(c["noise_seed"] > 1000000000 for c in plan["cases"])
    assert plan["primary"] == ["one_shot", "feedback"]
    initial = predict_once(audio, 44100, "cut", EnergyTarget("low", -3), lambda p: "invalid")
    result = script.metrics([initial.to_dict()])
    assert result["mae_db"] is None and result["successes"] == 0 and result["coverage"] == 0
